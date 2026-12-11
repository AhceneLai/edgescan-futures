"""Monte Carlo corrélé du résultat de la journée (5.3).

Chaque trade a trois issues (stop, clôture, objectif) avec les probabilités du modèle. Les issues
de plusieurs trades ne sont pas indépendantes : si le Nasdaq chute, un achat ES et un achat NQ
touchent leur stop ensemble, alors qu'un achat ES et une vente NQ se compensent.

Méthode (copule gaussienne) :
    1. corrélation des rendements ouverture -> clôture entre contrats, sur les 252 dernières séances
       connues au soir du signal (le trade se joue entre l'ouverture et la clôture de J+1) ;
    2. corrélation entre trades = corrélation des contrats x sens des deux trades ;
    3. pour chaque simulation, un tirage normal corrélé Z par trade, U = Φ(Z) uniforme :
         U < P(stop)            -> stop      (-1 R)
         U > 1 - P(objectif)    -> objectif  (+R_objectif)
         sinon                  -> clôture   (R tiré dans la distribution historique des sorties à
                                              la clôture du setup, au rang de U : plus U est haut,
                                              meilleure est la sortie)
    4. P&L en $ = R x valeur de 1 R de la position - frais, sommé sur les trades.

Les marginales restent exactement celles du modèle ; seule la dépendance vient des corrélations.
Limite : la corrélation des issues (catégorielles) est plus faible que celle des rendements, la
copule l'approxime. La validation historique (portfolio.py) vérifie ce que valent les annonces.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

CORR_LOOKBACK = 252
CORR_MIN_PERIODS = 60
VAR_LEVEL = 0.95
TIE_USD = 0.01  # deux pertes à moins d'un cent d'écart sont égales (issues discrètes)

# --------------------------------------------------------------------------- corrélations


def open_to_close_returns(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rendement log ouverture -> clôture de chaque séance (dates x contrats)."""
    return pd.DataFrame({key: np.log(df["close"] / df["open"]) for key, df in bars.items()}).sort_index()


def nearest_psd(c: np.ndarray) -> np.ndarray:
    """Matrice de corrélation valide la plus proche (valeurs propres négatives ramenées à 0)."""
    c = (np.asarray(c, dtype=float) + np.asarray(c, dtype=float).T) / 2
    vals, vecs = np.linalg.eigh(c)
    fixed = vecs @ np.diag(np.clip(vals, 0, None)) @ vecs.T
    d = np.sqrt(np.clip(np.diag(fixed), 1e-12, None))
    out = fixed / np.outer(d, d)
    np.fill_diagonal(out, 1.0)
    return out


def correlation_matrix(
    returns: pd.DataFrame,
    end: pd.Timestamp | None = None,
    lookback: int = CORR_LOOKBACK,
    min_periods: int = CORR_MIN_PERIODS,
) -> pd.DataFrame:
    """Corrélations entre contrats sur les `lookback` dernières séances jusqu'à `end` inclus.

    Seul le passé compte : rien après `end`. Une paire sans assez d'historique commun vaut 0.
    """
    past = returns if end is None else returns[returns.index <= end]
    corr = past.tail(lookback).corr(min_periods=min_periods).fillna(0.0)
    return pd.DataFrame(nearest_psd(corr.to_numpy()), index=corr.index, columns=corr.columns)


def trade_correlation(trades: pd.DataFrame, corr: pd.DataFrame | None) -> np.ndarray:
    """Corrélation entre les issues des trades : corrélation des contrats x sens des deux trades."""
    symbols = trades["symbol"].to_numpy()
    side = np.where(trades["direction"].to_numpy() == "long", 1.0, -1.0)
    k = len(trades)
    rho = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            if symbols[i] == symbols[j]:
                r = 1.0
            elif corr is not None and symbols[i] in corr.index and symbols[j] in corr.columns:
                r = float(corr.loc[symbols[i], symbols[j]])
            else:
                r = 0.0
            rho[i, j] = rho[j, i] = r * side[i] * side[j]
    return nearest_psd(rho)


def _factor(c: np.ndarray) -> np.ndarray:
    """L tel que L Lᵀ = c, valable aussi pour une matrice singulière (deux trades sur le même contrat)."""
    vals, vecs = np.linalg.eigh(c)
    return vecs * np.sqrt(np.clip(vals, 0, None))


# --------------------------------------------------------------------------- sorties à la clôture


def close_distributions(history: pd.DataFrame, close_r: pd.Series, min_samples: int = 20) -> dict[tuple, np.ndarray]:
    """Distribution des R bruts des sorties à la clôture, par (setup, sens), recentrée sur close_r.

    Recentrer garde la forme (dispersion) observée tout en gardant la même moyenne que l'espérance
    (risk.close_r_table, lissée vers 0) : Monte Carlo et espérance restent cohérents.
    """
    out = {}
    closes = history[history["outcome"] == "close"]
    for key, group in closes.groupby(["setup", "direction"]):
        r = np.sort(group["gross_r"].to_numpy(dtype=float))
        if len(r) >= min_samples:
            out[key] = np.sort(r - r.mean() + float(close_r.get(key, 0.0)))
    return out


# --------------------------------------------------------------------------- simulation


def simulate_day(
    picked: pd.DataFrame,
    corr: pd.DataFrame | None,
    n_sims: int = 20000,
    seed: int | None = 0,
    close_dists: dict[tuple, np.ndarray] | None = None,
    independent: bool = False,
) -> np.ndarray:
    """P&L simulés de la journée en $ (tableau de n_sims valeurs).

    independent : ignore toutes les corrélations (référence pour mesurer ce qu'elles apportent).

    picked : un trade par ligne, colonnes symbol, direction, setup, stop_atr, target_atr,
             p_stop, p_close, p_target, close_r (E[R | clôture]), r_usd (1 R de la position)
             et cost_usd (frais de la position).
    """
    k = len(picked)
    if k == 0:
        return np.zeros(n_sims)
    rng = np.random.default_rng(seed)
    rho = np.eye(k) if independent else trade_correlation(picked, corr)
    z = rng.standard_normal((n_sims, k)) @ _factor(rho).T
    u = stats.norm.cdf(z)

    p_stop = picked["p_stop"].to_numpy(dtype=float)
    p_close = picked["p_close"].to_numpy(dtype=float)
    p_target = picked["p_target"].to_numpy(dtype=float)
    reward = (picked["target_atr"] / picked["stop_atr"]).to_numpy(dtype=float)
    r = np.where(u < p_stop, -1.0, np.where(u > 1 - p_target, reward, np.nan))

    close_dists = close_dists or {}
    for i, (_, t) in enumerate(picked.iterrows()):
        in_close = np.isnan(r[:, i])
        if not in_close.any():
            continue
        dist = close_dists.get((t["setup"], t["direction"]))
        if dist is None or p_close[i] <= 0:
            r[in_close, i] = float(t["close_r"])
        else:
            rank = np.clip((u[in_close, i] - p_stop[i]) / p_close[i], 0, 1)
            values = np.interp(rank, np.linspace(0, 1, len(dist)), dist)
            r[in_close, i] = np.clip(values, -1.0, reward[i])
    pnl = r * picked["r_usd"].to_numpy(dtype=float) - picked["cost_usd"].to_numpy(dtype=float)
    return pnl.sum(axis=1)


def summarize(pnl: np.ndarray, equity: float | None = None, level: float = VAR_LEVEL) -> dict[str, float]:
    """Espérance, P(journée gagnante), perte à 95 % (VaR), perte moyenne au-delà (CVaR), pire cas."""
    pnl = np.asarray(pnl, dtype=float)
    var = max(-float(np.quantile(pnl, 1 - level)), 0.0)
    tail = pnl[-pnl >= var - TIE_USD]
    out = {
        "espérance ($)": float(pnl.mean()),
        "écart-type ($)": float(pnl.std()),
        "P(journée gagnante)": float((pnl > 0).mean()),
        f"perte à {level * 100:g} % ($)": var,
        "perte moyenne au-delà ($)": max(-float(tail.mean()), 0.0) if len(tail) else var,
        "pire cas simulé ($)": max(-float(pnl.min()), 0.0),
        "P(perte ≥ VaR)": float((-pnl >= var - TIE_USD).mean()),
    }
    if equity:
        out[f"perte à {level * 100:g} % (% capital)"] = var / equity * 100
    return out
