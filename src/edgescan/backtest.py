"""Validation walk-forward : le modèle n'est jamais évalué sur ce qu'il a vu.

4.1 walk_forward : l'historique est découpé en blocs d'environ un trimestre. Pour chaque bloc,
    on entraîne le modèle UNIQUEMENT sur les trades terminés avant le début du bloc, puis on
    prédit les trades du bloc. On obtient ainsi, pour chaque trade, la probabilité qu'on aurait
    réellement eue le soir du signal.
4.2 métriques : score de Brier (modèle vs fréquences par setup vs fréquence globale), courbe
    de calibration, profit factor, drawdown, espérance par setup.
4.3 sélection : « tout prendre » vs les trades retenus par le modèle vs les trades retenus avec
    les seules fréquences par setup. Le modèle doit faire mieux que les deux.
4.4 robustesse : frais doublés, paramètres stop / objectif à ±20 %, sous-périodes, contrats.

Règle : on regarde ces résultats, on ne règle rien dessus. Changer un paramètre parce que le
backtest est meilleur, c'est ajuster le passé ; le prochain backtest honnête devra se faire sur
des données jamais vues (paper trading, phase 11).
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .dataset import OUTCOMES, build_dataset
from .model import PROBA_COLUMNS, ProbModel
from .risk import close_r_table, expected_r
from .sessions import trading_days

BASELINE_COLUMNS = [f"b_{o}" for o in OUTCOMES]  # fréquences par setup et sens
NAIVE_COLUMNS = [f"n_{o}" for o in OUTCOMES]  # fréquence globale, tous setups confondus
TRADING_DAYS_PER_YEAR = 252
MIN_TRADES_FOR_STATS = 20  # en dessous, t-stat et Sharpe ne veulent rien dire


# --------------------------------------------------------------------------- 4.1


def block_starts(trades: pd.DataFrame, every: int, min_train: int, offset: int = 0) -> list[pd.Timestamp]:
    """Débuts des blocs de test : tous les `every` jours de cotation, dès que `min_train` trades sont connus.

    La grille est ancrée au 1er janvier de la première année de l'historique (+ `offset` jours de
    cotation) : ajouter quelques jours de données ne décale pas tous les réentraînements.
    """
    dates = trades["entry_date"]
    if len(dates) <= min_train:
        return []
    # Premier jour où au moins `min_train` trades sont terminés (plusieurs trades peuvent partager une date).
    later = dates[dates > dates.iloc[min_train - 1]]
    if later.empty:
        return []
    anchor = pd.Timestamp(year=dates.iloc[0].year, month=1, day=1)
    grid = trading_days(anchor, dates.iloc[-1])[offset::every]
    return list(grid[grid >= later.iloc[0]])


def walk_forward(trades: pd.DataFrame, cfg: dict, offset: int = 0) -> pd.DataFrame:
    """Prédictions hors échantillon de chaque trade testable (voir le docstring du module).

    offset : décale la grille de réentraînement de N jours de cotation (test de robustesse).
    Colonnes ajoutées : p_* (modèle), b_* (fréquences par setup), n_* (fréquence globale),
    er_model / er_baseline (espérance nette en R), block_start, train_end, n_train.
    """
    mcfg = cfg["model"]
    every, min_train = int(mcfg.get("retrain_every_days", 63)), int(mcfg.get("min_train_samples", 400))
    starts = block_starts(trades, every, min_train, offset)
    if not starts:
        return pd.DataFrame()
    ends = [*starts[1:], pd.Timestamp.max]
    jobs = (delayed(_predict_block)(trades, start, end, mcfg) for start, end in zip(starts, ends, strict=True))
    blocks = [b for b in Parallel(n_jobs=int(mcfg.get("n_jobs", 2)))(jobs) if b is not None]
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()


def _predict_block(trades: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, mcfg: dict) -> pd.DataFrame | None:
    """Entraîne sur les trades entrés avant `start`, prédit ceux entrés dans [start, end)."""
    train = trades[trades["entry_date"] < start]
    test = trades[(trades["entry_date"] >= start) & (trades["entry_date"] < end)]
    if test.empty:
        return None
    model = ProbModel(mcfg).fit(train)
    probs = model.predict_proba(test)
    base = model.baseline_.predict_proba(test)
    close_r = close_r_table(train)

    block = test.copy()
    block[PROBA_COLUMNS] = probs.to_numpy()
    block[BASELINE_COLUMNS] = base.to_numpy()
    block[NAIVE_COLUMNS] = np.tile(model.baseline_.global_.to_numpy(), (len(test), 1))
    block["er_model"] = expected_r(probs, test, close_r)
    block["er_baseline"] = expected_r(base.set_axis(PROBA_COLUMNS, axis=1), test, close_r)
    block["block_start"] = start
    block["train_end"] = train["entry_date"].max()
    block["n_train"] = len(train)
    return block


# --------------------------------------------------------------------------- 4.2


def brier(p: np.ndarray, outcome: pd.Series) -> float:
    """Score de Brier multiclasse : 0 = parfait, plus bas = meilleur."""
    y = pd.get_dummies(outcome).reindex(columns=OUTCOMES, fill_value=0).to_numpy(float)
    return float(np.mean(np.sum((np.asarray(p) - y) ** 2, axis=1)))


def brier_scores(pred: pd.DataFrame) -> dict[str, float]:
    return {
        "modèle": brier(pred[PROBA_COLUMNS].to_numpy(), pred["outcome"]),
        "fréquences par setup": brier(pred[BASELINE_COLUMNS].to_numpy(), pred["outcome"]),
        "fréquence globale": brier(pred[NAIVE_COLUMNS].to_numpy(), pred["outcome"]),
    }


def calibration_table(p: pd.Series, hit: pd.Series, edges=(0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 1.0)) -> pd.DataFrame:
    """Par tranche de probabilité annoncée : nombre de trades, probabilité moyenne, fréquence réelle."""
    labels = [f"{a:.0%}–{b:.0%}" for a, b in zip(edges[:-1], edges[1:], strict=True)]
    bins = pd.cut(p, list(edges), labels=labels, include_lowest=True)
    table = pd.DataFrame({"p": p, "hit": hit.astype(float)}).groupby(bins, observed=True)
    return table.agg(n=("hit", "size"), annoncé=("p", "mean"), réel=("hit", "mean"))


def daily_r(trades: pd.DataFrame, r_col: str = "net_r") -> pd.Series:
    """R gagnés ou perdus par séance (plusieurs trades le même jour s'additionnent)."""
    return trades.groupby("entry_date")[r_col].sum().sort_index()


def max_drawdown(daily: pd.Series) -> float:
    """Plus forte baisse de la courbe de gains cumulés, en R (valeur positive)."""
    if daily.empty:
        return 0.0
    equity = daily.cumsum()
    return float((equity.cummax().clip(lower=0) - equity).max())


def trade_stats(trades: pd.DataFrame, r_col: str = "net_r") -> dict[str, float]:
    """Statistiques de trading d'un ensemble de trades (R nets de frais)."""
    r = trades[r_col]
    if r.empty:
        return {"trades": 0}
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    daily = daily_r(trades, r_col)
    years = max((trades["entry_date"].max() - trades["entry_date"].min()).days / 365.25, 1 / 12)
    enough = len(r) >= MIN_TRADES_FOR_STATS and r.std() > 0 and daily.std() > 0
    return {
        "trades": int(len(r)),
        "trades/an": len(r) / years,
        "gagnants": float((r > 0).mean()),
        "espérance (R)": float(r.mean()),
        "total (R)": float(r.sum()),
        "profit factor": float(gains / losses) if losses > 0 else float("inf"),
        "drawdown max (R)": max_drawdown(daily),
        "Sharpe (R/jour)": float(daily.mean() / daily.std() * np.sqrt(TRADING_DAYS_PER_YEAR)) if enough else np.nan,
        # |t| < 2 : l'espérance n'est pas distinguable de 0 (le hasard suffit à l'expliquer).
        "t-stat": float(r.mean() / (r.std() / np.sqrt(len(r)))) if enough else np.nan,
    }


def stats_by(trades: pd.DataFrame, column: str, r_col: str = "net_r") -> pd.DataFrame:
    return pd.DataFrame({key: trade_stats(group, r_col) for key, group in trades.groupby(column)}).T


# --------------------------------------------------------------------------- 4.3


def selections(pred: pd.DataFrame, cfg: dict, er_shift: float = 0.0) -> dict[str, pd.Series]:
    """Masques des trades retenus. Règle de config.yaml (section selection), fixée avant le backtest.

    er_shift : frais supplémentaires en R (tests de robustesse « frais doublés »).
    """
    sel = cfg["selection"]
    min_p, min_er = float(sel["min_prob_target"]), float(sel["min_expected_r"])
    return {
        "tout prendre": pd.Series(True, index=pred.index),
        "sélection modèle": (pred["p_target"] >= min_p) & (pred["er_model"] - er_shift >= min_er),
        "sélection fréquences": (pred["b_target"] >= min_p) & (pred["er_baseline"] - er_shift >= min_er),
    }


def compare_selections(pred: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    return pd.DataFrame({name: trade_stats(pred[mask]) for name, mask in selections(pred, cfg).items()}).T


def quintiles(pred: pd.DataFrame, score: str = "er_model") -> pd.DataFrame:
    """Résultat réel par quintile d'espérance annoncée. Un modèle utile classe bien : Q5 > Q1."""
    q = pd.qcut(pred[score].rank(method="first"), 5, labels=["Q1 (pires)", "Q2", "Q3", "Q4", "Q5 (meilleurs)"])
    return pred.groupby(q, observed=True).agg(
        trades=("net_r", "size"),
        annoncé=(score, "mean"),
        réel=("net_r", "mean"),
        objectif=("outcome", lambda o: (o == "target").mean()),
    )


# --------------------------------------------------------------------------- 4.4


def scale_setups(cfg: dict, stop: float = 1.0, target: float = 1.0) -> dict:
    """Copie de la config avec les distances de stop et d'objectif multipliées."""
    out = copy.deepcopy(cfg)
    for params in out["setups"].values():
        params["stop_atr"] = params["stop_atr"] * stop
        params["target_atr"] = params["target_atr"] * target
    return out


def top_quintile(pred: pd.DataFrame) -> pd.Series:
    return pred["er_model"].rank(pct=True) > 0.8


def robustness(
    bars: dict[str, pd.DataFrame],
    pred: pd.DataFrame,
    cfg: dict,
    trades: pd.DataFrame | None = None,
    on_variant: Callable[[str, dict, pd.DataFrame], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Les mêmes conclusions tiennent-elles quand on change les hypothèses ?

    trades     : trades de développement (sans l'échantillon réservé) ; reconstruits sinon.
    on_variant : appelé avec (nom, config, prédictions) pour chaque variante de paramètres, qui est un
                 nouvel essai à inscrire au journal (validation.record_trial).
    """
    out = {}

    # Dates de réentraînement décalées : le résultat ne doit pas dépendre du jour où tombe chaque bloc.
    if trades is None:
        trades, _ = build_dataset(bars, cfg)
    shifts = {}
    for days in (0, 21, 42):
        variant = pred if days == 0 else walk_forward(trades, cfg, offset=days)
        common = variant[variant["entry_date"] >= pred["entry_date"].min()]
        top = trade_stats(common[top_quintile(common)])
        shifts[f"décalage {days} j"] = {
            "Brier modèle": brier_scores(common)["modèle"],
            "meilleur quintile (R/trade)": top["espérance (R)"],
            "meilleur quintile (t-stat)": top["t-stat"],
        }
    out["dates de réentraînement décalées"] = pd.DataFrame(shifts).T

    # Frais doublés : mêmes issues, mêmes probabilités, mais chaque trade coûte 2 fois plus.
    doubled = pred.assign(net_r=pred["net_r"] - pred["cost_r"])
    masks = selections(doubled.assign(er_model=pred["er_model"] - pred["cost_r"]), cfg)
    masks["sélection fréquences"] = (pred["b_target"] >= cfg["selection"]["min_prob_target"]) & (
        pred["er_baseline"] - pred["cost_r"] >= cfg["selection"]["min_expected_r"]
    )
    out["frais doublés"] = pd.DataFrame({n: trade_stats(doubled[m]) for n, m in masks.items()}).T

    # Paramètres ±20 % : il faut relabelliser et réentraîner (les issues changent).
    rows = {}
    for label, kwargs in {
        "stop -20 %": {"stop": 0.8},
        "stop +20 %": {"stop": 1.2},
        "objectif -20 %": {"target": 0.8},
        "objectif +20 %": {"target": 1.2},
    }.items():
        variant_cfg = scale_setups(cfg, **kwargs)
        variant_trades, _ = build_dataset(bars, variant_cfg)
        variant_trades = variant_trades[variant_trades["entry_date"] <= trades["entry_date"].max()]
        variant = walk_forward(variant_trades, variant_cfg)
        if on_variant is not None:
            on_variant(label, variant_cfg, variant)
        sel = selections(variant, variant_cfg)
        scores = brier_scores(variant)
        rows[label] = {
            "Brier modèle": scores["modèle"],
            "Brier fréquences": scores["fréquences par setup"],
            "tout prendre (R/trade)": variant["net_r"].mean(),
            "sélection modèle (trades)": int(sel["sélection modèle"].sum()),
            "sélection modèle (R/trade)": variant.loc[sel["sélection modèle"], "net_r"].mean(),
        }
    out["paramètres ±20 %"] = pd.DataFrame(rows).T

    model_sel = selections(pred, cfg)["sélection modèle"]
    year = pred["entry_date"].dt.year.rename("année")
    out["par année (tout prendre)"] = stats_by(pred.assign(année=year), "année")
    out["par année (sélection modèle)"] = stats_by(pred[model_sel].assign(année=year[model_sel]), "année")
    out["par contrat (tout prendre)"] = stats_by(pred, "symbol")
    out["par contrat (sélection modèle)"] = stats_by(pred[model_sel], "symbol")
    return out
