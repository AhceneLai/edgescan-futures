"""Le système de risque rejoué sur l'historique (phase 5) : taille, limites et Monte Carlo, jour par jour.

Pour chaque soir de signal du walk-forward, avec uniquement ce qui était connu ce soir-là
(probabilités hors échantillon, corrélations des 252 séances précédentes, sorties à la clôture des
trades déjà terminés) :
    1. apply_limits choisit les trades et leur taille ;
    2. le Monte Carlo annonce la distribution du résultat de la journée ;
    3. on compare avec le résultat réel.

Deux questions :
    * Les limites sont-elles respectées ? (aucune journée ne doit perdre plus que la limite)
    * Le Monte Carlo dit-il vrai ? Si ses annonces sont justes, la fréquence réelle des journées
      gagnantes et des pertes au-delà de la VaR doit correspondre à la moyenne annoncée. On compare
      avec un Monte Carlo qui ignore les corrélations : il doit sous-estimer les mauvaises journées.

Le capital est fixe (pas de réinvestissement des gains) : les journées restent comparables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import backtest as bt
from .montecarlo import TIE_USD, close_distributions, correlation_matrix, open_to_close_returns, simulate_day, summarize
from .risk import apply_limits, close_r_lookup, close_r_table, limits

Z_SIGNIFICANT = 2.0


def risk_backtest(
    pred: pd.DataFrame,
    history: pd.DataFrame,
    bars: dict[str, pd.DataFrame],
    cfg: dict,
    candidates: pd.Series | None = None,
    n_sims: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Rejoue le système de risque sur les prédictions du walk-forward.

    pred       : sortie de backtest.walk_forward (probabilités hors échantillon, er_model, block_start)
    history    : trades labellisés (ceux entrés avant chaque bloc servent aux sorties à la clôture)
    candidates : masque des trades proposés chaque soir (par défaut tous, triés par espérance du modèle)
    Renvoie {"days": une ligne par soir, "decisions": la décision pour chaque candidat}.
    """
    mc = cfg.get("montecarlo", {})
    n_sims = int(n_sims or mc.get("n_sims_backtest", 4000))
    seed = int(mc.get("seed", 42))
    equity = float(cfg["account"]["equity"])
    returns = open_to_close_returns(bars)
    pool = pred if candidates is None else pred[candidates]

    blocks = {}
    for start in pool["block_start"].unique():
        past = history[history["entry_date"] < start]
        cr = close_r_table(past)
        blocks[start] = (cr, close_distributions(past, cr))

    days, decisions = [], []
    for n, (date, day) in enumerate(pool.groupby("date", sort=True)):
        corr = correlation_matrix(returns, end=date)
        dec = apply_limits(day.assign(er=day["er_model"]), cfg, corr)
        decisions.append(day[["date", "symbol", "setup", "direction"]].join(dec))
        taken = dec["taken"]
        row = {"date": date, "candidats": len(day), "pris": int(taken.sum())}
        if taken.any():
            picked = day[taken]
            sizes = dec[taken]
            cr, dists = blocks[picked["block_start"].iloc[0]]
            sim_in = picked.assign(close_r=close_r_lookup(picked, cr), r_usd=sizes["r_usd"], cost_usd=sizes["cost_usd"])
            pnl = float((picked["gross_r"] * sizes["r_usd"] - sizes["cost_usd"]).sum())
            row.update({"risque ($)": float(sizes["risk_usd"].sum()), "P&L ($)": pnl})
            for tag, independent in (("corr", False), ("indep", True)):
                sims = simulate_day(sim_in, corr, n_sims, seed + n, dists, independent=independent)
                s = summarize(sims, equity)
                var = s["perte à 95 % ($)"]
                row.update(
                    {
                        f"{tag}_mean": s["espérance ($)"],
                        f"{tag}_var": s["écart-type ($)"] ** 2,
                        f"{tag}_p_win": s["P(journée gagnante)"],
                        f"{tag}_VaR": var,
                        f"{tag}_p_tail": s["P(perte ≥ VaR)"],
                        f"{tag}_tail_hit": bool(-pnl >= var - TIE_USD),
                    }
                )
        days.append(row)
    out_days = pd.DataFrame(days)
    out_decisions = pd.concat(decisions) if decisions else pd.DataFrame()
    return {"days": out_days, "decisions": out_decisions}


def risk_summary(result: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    """Le système de risque sur l'historique : activité, résultat en $, pire journée vs limite."""
    days, dec = result["days"], result["decisions"]
    equity = float(cfg["account"]["equity"])
    active = days[days["pris"] > 0] if not days.empty else days
    if active.empty:
        return pd.DataFrame({"valeur": {"jours avec trade": 0}})
    taken = dec[dec["taken"]]
    pnl = active.set_index("date")["P&L ($)"]
    limit = limits(cfg)["max_daily_loss"]
    worst = -float(pnl.min())
    rows = {
        "soirs avec signal": len(days),
        "jours avec trade": len(active),
        "trades pris": len(taken),
        "trades refusés": int((~dec["taken"]).sum()),
        "trades réduits": int(dec["reason"].str.startswith("réduit").sum()),
        "positions 100 % micros": float(((taken["n_standard"] == 0) & (taken["n_micro"] > 0)).mean()),
        "risque moyen par trade (% capital)": float(taken["risk_usd"].mean() / equity * 100),
        "P&L total ($)": float(pnl.sum()),
        "P&L moyen par jour de trade ($)": float(pnl.mean()),
        "journées gagnantes": float((pnl > 0).mean()),
        "drawdown max ($)": bt.max_drawdown(pnl),
        "drawdown max (% capital)": bt.max_drawdown(pnl) / equity * 100,
        "pire journée ($)": worst,
        "pire journée (% capital)": worst / equity * 100,
        "limite de perte du jour (% capital)": limit / equity * 100,
        "journées au-delà de la limite": int((-pnl > limit + TIE_USD).sum()),
    }
    return pd.DataFrame({"valeur": rows})


def decision_reasons(result: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Pourquoi les trades ont été réduits ou refusés."""
    dec = result["decisions"]
    if dec.empty:
        return pd.DataFrame(columns=["trades"])
    reasons = dec.loc[dec["reason"] != "", "reason"]
    return reasons.value_counts().rename("trades").to_frame()


def mc_calibration(result: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Annonces du Monte Carlo vs réalité, avec et sans corrélations.

    z = (réalisé - annoncé) cumulé / écart-type attendu. |z| < 2 : les annonces sont compatibles
    avec la réalité. z > 2 sur « perte ≥ VaR » : les mauvaises journées sont plus fréquentes qu'annoncé.
    """
    days = result["days"]
    active = days[days["pris"] > 0] if not days.empty else days
    if active.empty:
        return pd.DataFrame()
    pnl = active["P&L ($)"]
    rows = {}
    for tag, name in (("corr", "corrélé"), ("indep", "indépendant")):
        n = len(active)
        mean_z = (pnl - active[f"{tag}_mean"]).sum() / np.sqrt(active[f"{tag}_var"].sum())
        win = (pnl > 0).astype(float)
        p_win = active[f"{tag}_p_win"]
        tail = active[f"{tag}_tail_hit"].astype(float)
        p_tail = active[f"{tag}_p_tail"]
        rows[f"{name} — espérance ($/jour)"] = {
            "annoncé": active[f"{tag}_mean"].mean(),
            "réalisé": pnl.mean(),
            "z": float(mean_z),
            "jours": n,
        }
        rows[f"{name} — P(journée gagnante)"] = {
            "annoncé": p_win.mean(),
            "réalisé": win.mean(),
            "z": _binomial_z(win, p_win),
            "jours": n,
        }
        rows[f"{name} — P(perte ≥ VaR 95 %)"] = {
            "annoncé": p_tail.mean(),
            "réalisé": tail.mean(),
            "z": _binomial_z(tail, p_tail),
            "jours": n,
        }
    return pd.DataFrame(rows).T


def _binomial_z(hit: pd.Series, p: pd.Series) -> float:
    var = float((p * (1 - p)).sum())
    return float((hit - p).sum() / np.sqrt(var)) if var > 0 else float("nan")
