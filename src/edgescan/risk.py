"""Gestion du risque (phase 5) : espérance nette, taille de position, limites de la journée.

5.1 Espérance nette d'un trade, en R puis en $ (expected_r, expected_usd).
5.2 Taille de position (position_size) : la perte au stop, frais compris, ne dépasse jamais le budget
    de risque (0,5 % du capital par défaut). Les contrats standards passent d'abord (frais plus bas
    par point), puis des micros (1/10 de la taille) complètent le budget ; si un seul standard est
    trop gros, on bascule entièrement sur les micros.
5.4 Limites (apply_limits) : nombre de trades par jour, perte maximale de la journée, risque cumulé
    sur des positions qui perdent ensemble (corrélées), pas de positions opposées sur un même contrat.
    Un trade qui dépasse une limite est d'abord réduit ; refusé seulement s'il ne reste pas un micro.

Le Monte Carlo de la journée (5.3) est dans montecarlo.py.

Conventions : 1 R = la perte au stop hors frais (distance au stop x valeur du point). Les montants
sont en $. Les tailles sont calculées sur un capital fixe (config.yaml, account.equity).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import cost_per_contract

CLOSE_R_SMOOTHING = 20  # poids (en trades) de l'hypothèse « 0 R » pour les petits échantillons
EPS = 1e-9

# --------------------------------------------------------------------------- 5.1 espérance


def close_r_table(trades: pd.DataFrame) -> pd.Series:
    """E[R brut | sortie à la clôture] par (setup, sens), appris sur des trades passés.

    Lissé vers 0 : avec peu d'exemples, on ne suppose pas qu'une sortie à la clôture rapporte.
    """
    closes = trades[trades["outcome"] == "close"]
    grouped = closes.groupby(["setup", "direction"])["gross_r"]
    return grouped.sum() / (grouped.size() + CLOSE_R_SMOOTHING)


def close_r_lookup(trades: pd.DataFrame, close_r: pd.Series) -> pd.Series:
    """E[R | clôture] de chaque trade (0 pour un couple setup/sens inconnu)."""
    keys = pd.MultiIndex.from_frame(trades[["setup", "direction"]])
    return pd.Series(close_r.reindex(keys).to_numpy(), index=trades.index, dtype=float).fillna(0.0)


def expected_r(probs: pd.DataFrame, trades: pd.DataFrame, close_r: pd.Series) -> pd.Series:
    """Espérance nette d'un trade, en R :

        E[R] = P(objectif) x R_objectif - P(stop) x 1 + P(clôture) x E[R | clôture] - frais

    probs   : colonnes p_target, p_stop, p_close (même index que trades)
    trades  : colonnes setup, direction, stop_atr, target_atr, cost_r
    close_r : sortie de close_r_table, apprise sur le passé uniquement
    """
    reward = trades["target_atr"] / trades["stop_atr"]
    on_close = close_r_lookup(trades, close_r)
    return probs["p_target"] * reward - probs["p_stop"] + probs["p_close"] * on_close - trades["cost_r"]


def cost_r(trades: pd.DataFrame, cfg: dict) -> pd.Series:
    """Frais d'un aller-retour d'un contrat standard, en R (comme la colonne cost_r des trades labellisés)."""
    points = stop_points(trades)
    cost = trades["symbol"].map(lambda k: cost_per_contract(cfg["contracts"][k], cfg["costs"]))
    mult = trades["symbol"].map(lambda k: cfg["contracts"][k]["multiplier"])
    return cost / (points * mult)


def expected_usd(er_net: pd.Series, trade_cost_r: pd.Series, sizes: pd.DataFrame) -> pd.Series:
    """Espérance en $ à la taille choisie.

    er_net est net des frais d'un contrat standard ; on remet les frais réels de la position
    (les micros coûtent plus cher par point) : E[$] = (E[R] + frais_R) x R_$ - frais_$.
    """
    gross = er_net + trade_cost_r
    return gross * sizes["r_usd"] - sizes["cost_usd"]


# --------------------------------------------------------------------------- 5.2 taille


def stop_points(trades: pd.DataFrame) -> pd.Series:
    """Distance entre l'entrée et le stop, en points (connue dès le signal : stop_atr x ATR)."""
    return trades["stop_atr"] * trades["atr"]


def risk_budget_usd(cfg: dict) -> float:
    """Perte maximale autorisée au stop pour un trade, en $."""
    acc = cfg["account"]
    return float(acc["equity"]) * float(acc["risk_per_trade_pct"]) / 100


def micro_spec(cfg: dict, key: str) -> dict | None:
    micro = cfg["contracts"][key].get("micro")
    return cfg.get("micros", {}).get(micro) if micro else None


def size_one(points: float, spec: dict, micro: dict | None, costs: dict, budget: float) -> dict:
    """Nombre de standards et de micros pour que la perte au stop, frais compris, reste ≤ budget."""
    risk_std = points * spec["multiplier"] + cost_per_contract(spec, costs)
    n_std = int(np.floor(budget / risk_std + EPS)) if budget > 0 and points > 0 else 0
    n_micro = 0
    if micro is not None and points > 0:
        risk_micro = points * micro["multiplier"] + cost_per_contract(micro, costs)
        rest = budget - n_std * risk_std
        n_micro = int(np.floor(rest / risk_micro + EPS)) if rest > 0 else 0
    point_value = n_std * spec["multiplier"] + (n_micro * micro["multiplier"] if micro else 0)
    cost = n_std * cost_per_contract(spec, costs) + (n_micro * cost_per_contract(micro, costs) if micro else 0)
    return {
        "n_standard": n_std,
        "n_micro": n_micro,
        "point_value": point_value,  # $ par point de la position entière
        "r_usd": points * point_value,  # 1 R de la position, hors frais
        "cost_usd": cost,
        "risk_usd": points * point_value + cost,  # perte au stop, frais compris
    }


def position_size(trades: pd.DataFrame, cfg: dict, budget: float | pd.Series | None = None) -> pd.DataFrame:
    """Taille de chaque trade (index de `trades`).

    trades : colonnes symbol, stop_atr, atr. budget : risque max en $ (par défaut risk_budget_usd).
    Colonnes : n_standard, n_micro, point_value, r_usd, cost_usd, risk_usd, risk_pct, size (texte).
    """
    if budget is None:
        budget = risk_budget_usd(cfg)
    budgets = pd.Series(budget, index=trades.index, dtype=float)
    points = stop_points(trades)
    rows = []
    for i, t in trades.iterrows():
        key = t["symbol"]
        rows.append(size_one(float(points[i]), cfg["contracts"][key], micro_spec(cfg, key), cfg["costs"], float(budgets[i])))
    out = pd.DataFrame(rows, index=trades.index)
    if out.empty:
        out = pd.DataFrame(columns=["n_standard", "n_micro", "point_value", "r_usd", "cost_usd", "risk_usd"], index=trades.index)
    out["risk_pct"] = out["risk_usd"].astype(float) / float(cfg["account"]["equity"]) * 100
    out["size"] = [describe_size(t["symbol"], s, cfg) for (_, t), (_, s) in zip(trades.iterrows(), out.iterrows(), strict=True)]
    return out


def describe_size(key: str, size: pd.Series | dict, cfg: dict) -> str:
    """Ex. « 2 ES + 3 MES », « 4 MES », « aucun »."""
    parts = []
    if size["n_standard"]:
        parts.append(f"{int(size['n_standard'])} {key}")
    if size["n_micro"]:
        parts.append(f"{int(size['n_micro'])} {cfg['contracts'][key].get('micro', 'micro')}")
    return " + ".join(parts) or "aucun"


# --------------------------------------------------------------------------- 5.4 limites


def limits(cfg: dict) -> dict[str, float]:
    """Limites de la journée, en $ (sauf le nombre de trades et le seuil de corrélation)."""
    acc = cfg["account"]
    equity = float(acc["equity"])
    return {
        "max_trades": int(acc.get("max_trades_per_day", 3)),
        "max_daily_loss": equity * float(acc.get("max_daily_loss_pct", 1.5)) / 100,
        "max_correlated_risk": equity * float(acc.get("max_correlated_risk_pct", 1.0)) / 100,
        "correlation_threshold": float(acc.get("correlation_threshold", 0.7)),
    }


def loses_together(a: pd.Series, b: pd.Series, corr: pd.DataFrame, threshold: float) -> bool:
    """Deux positions perdent-elles ensemble ? Corrélation des contrats x sens des deux trades ≥ seuil."""
    rho = 1.0 if a["symbol"] == b["symbol"] else _rho(corr, a["symbol"], b["symbol"])
    side = (1 if a["direction"] == "long" else -1) * (1 if b["direction"] == "long" else -1)
    return rho * side >= threshold


def _rho(corr: pd.DataFrame | None, a: str, b: str) -> float:
    if corr is None or a not in corr.index or b not in corr.columns:
        return 0.0
    value = corr.loc[a, b]
    return 0.0 if pd.isna(value) else float(value)


def apply_limits(
    candidates: pd.DataFrame,
    cfg: dict,
    corr: pd.DataFrame | None = None,
    day_pnl_usd: float = 0.0,
    priority: str = "er",
) -> pd.DataFrame:
    """Choisit les trades de la journée et leur taille en respectant toutes les limites.

    candidates  : trades proposés (colonnes symbol, direction, stop_atr, atr et `priority`).
    corr        : corrélations entre contrats (montecarlo.correlation_matrix), connues au soir du signal.
    day_pnl_usd : résultat déjà réalisé dans la journée ; une perte réduit ce qu'il reste à risquer
                  (un gain ne l'augmente pas).
    Les candidats sont examinés du plus prometteur au moins prometteur. Chacun reçoit le plus petit
    des budgets restants (par trade, journée, groupe corrélé) ; refusé s'il ne reste pas un micro.

    Renvoie, à l'index de `candidates` : taken, reason, et les colonnes de position_size.
    """
    lim = limits(cfg)
    per_trade = risk_budget_usd(cfg)
    day_left = lim["max_daily_loss"] + min(day_pnl_usd, 0.0)
    stopped_for_the_day = day_left <= 0
    order = candidates.sort_values(priority, ascending=False, kind="stable").index
    taken: list = []
    rows = {}
    for i in order:
        c = candidates.loc[i]
        reason = ""
        budget = per_trade
        binding = ""
        if stopped_for_the_day:
            reason = "perte max du jour atteinte"
        elif len(taken) >= lim["max_trades"]:
            reason = f"déjà {lim['max_trades']} trades aujourd'hui"
        elif any(candidates.loc[j, "symbol"] == c["symbol"] and candidates.loc[j, "direction"] != c["direction"] for j in taken):
            reason = f"position opposée déjà prise sur {c['symbol']}"
        else:
            together = [j for j in taken if loses_together(c, candidates.loc[j], corr, lim["correlation_threshold"])]
            cluster_left = lim["max_correlated_risk"] - sum(rows[j]["risk_usd"] for j in together)
            for name, left in (("perte max du jour", day_left), ("risque corrélé", cluster_left)):
                if left < budget:
                    budget, binding = left, name
        size = position_size(candidates.loc[[i]], cfg, budget=max(budget, 0.0) if not reason else 0.0).iloc[0].to_dict()
        if not reason and size["n_standard"] + size["n_micro"] == 0:
            reason = f"limite atteinte : {binding}" if binding else "stop trop large pour le capital (même 1 micro)"
        ok = not reason
        if ok:
            taken.append(i)
            day_left -= size["risk_usd"]
            full = position_size(candidates.loc[[i]], cfg, budget=per_trade).iloc[0]
            if size["risk_usd"] < full["risk_usd"] - EPS:
                reason = f"réduit : {binding}"
        rows[i] = {**size, "taken": ok, "reason": reason}
    out = pd.DataFrame.from_dict(rows, orient="index").reindex(candidates.index)
    if out.empty:
        out = pd.DataFrame(columns=["taken", "reason"], index=candidates.index)
    out["taken"] = out["taken"].astype(bool)
    return out
