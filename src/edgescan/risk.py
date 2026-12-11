"""Espérance nette, taille de position et Monte Carlo du P&L de la journée."""

from __future__ import annotations

import pandas as pd

CLOSE_R_SMOOTHING = 20  # poids (en trades) de l'hypothèse « 0 R » pour les petits échantillons


def close_r_table(trades: pd.DataFrame) -> pd.Series:
    """E[R brut | sortie à la clôture] par (setup, sens), appris sur des trades passés.

    Lissé vers 0 : avec peu d'exemples, on ne suppose pas qu'une sortie à la clôture rapporte.
    """
    closes = trades[trades["outcome"] == "close"]
    grouped = closes.groupby(["setup", "direction"])["gross_r"]
    return grouped.sum() / (grouped.size() + CLOSE_R_SMOOTHING)


def expected_r(probs: pd.DataFrame, trades: pd.DataFrame, close_r: pd.Series) -> pd.Series:
    """Espérance nette d'un trade, en R :

        E[R] = P(objectif) x R_objectif - P(stop) x 1 + P(clôture) x E[R | clôture] - frais

    probs   : colonnes p_target, p_stop, p_close (même index que trades)
    trades  : colonnes setup, direction, stop_atr, target_atr, cost_r
    close_r : sortie de close_r_table, apprise sur le passé uniquement
    """
    reward = trades["target_atr"] / trades["stop_atr"]
    keys = pd.MultiIndex.from_frame(trades[["setup", "direction"]])
    on_close = pd.Series(close_r.reindex(keys).to_numpy(), index=trades.index).fillna(0.0)
    return probs["p_target"] * reward - probs["p_stop"] + probs["p_close"] * on_close - trades["cost_r"]


def position_size(trades: pd.DataFrame, cfg: dict) -> pd.Series:
    # TODO: contrats = floor(capital * risque% / (distance_stop * multiplicateur))
    raise NotImplementedError


def simulate_day(picked: pd.DataFrame, cfg: dict) -> dict:
    # TODO: Monte Carlo -> espérance, P(journée gagnante), VaR 95 %
    raise NotImplementedError
