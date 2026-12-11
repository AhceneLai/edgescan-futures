"""Tests du système de risque rejoué sur l'historique (phase 5) et de sa place dans le rapport."""

import numpy as np
import pandas as pd
import pytest

from edgescan import backtest as bt
from edgescan import portfolio
from edgescan.backtest_report import write_report
from edgescan.dataset import build_dataset
from edgescan.synthetic import make_synthetic

CFG = {
    "contracts": {
        "ES": {"multiplier": 50, "tick": 0.25, "micro": "MES"},
        "NQ": {"multiplier": 20, "tick": 0.25, "micro": "MNQ"},
    },
    "micros": {
        "MES": {"multiplier": 5, "tick": 0.25, "commission_per_side": 0.85},
        "MNQ": {"multiplier": 2, "tick": 0.25, "commission_per_side": 0.85},
    },
    "costs": {"commission_per_side": 2.5, "slippage_ticks_per_side": 1},
    "account": {
        "equity": 100_000,
        "risk_per_trade_pct": 0.5,
        "max_trades_per_day": 2,
        "max_daily_loss_pct": 0.8,
        "max_correlated_risk_pct": 0.7,
        "correlation_threshold": 0.7,
    },
    "setups": {
        "trend_pullback": {"stop_atr": 0.5, "target_atr": 0.75},
        "donchian_breakout": {"stop_atr": 0.5, "target_atr": 1.0},
        "nr7_breakout": {"stop_atr": 0.4, "target_atr": 0.8},
        "bollinger_reversion": {"stop_atr": 0.5, "target_atr": 0.5},
    },
    "model": {"min_train_samples": 300, "retrain_every_days": 126, "calibration_folds": 3, "random_state": 0, "n_jobs": 1},
    "selection": {"min_prob_target": 0.2, "min_expected_r": 0.0},
    "montecarlo": {"n_sims_backtest": 1000, "seed": 1},
}


@pytest.fixture(scope="module")
def bars():
    return {k: make_synthetic(k, n_days=1100, seed=4) for k in CFG["contracts"]}


@pytest.fixture(scope="module")
def trades(bars):
    return build_dataset(bars, CFG)[0]


@pytest.fixture(scope="module")
def pred(trades):
    return bt.walk_forward(trades, CFG)


@pytest.fixture(scope="module")
def result(pred, trades, bars):
    return portfolio.risk_backtest(pred, trades, bars, CFG)


def test_every_candidate_gets_a_decision(pred, result):
    days, dec = result["days"], result["decisions"]
    assert len(dec) == len(pred)
    assert days["candidats"].sum() == len(pred)
    assert days["pris"].sum() == dec["taken"].sum()
    assert (days["pris"] <= CFG["account"]["max_trades_per_day"]).all()
    refused = dec[~dec["taken"]]
    assert (refused["reason"] != "").all()


def test_limits_hold_every_day(result):
    days = result["days"]
    active = days[days["pris"] > 0]
    assert not active.empty
    assert (active["risque ($)"] <= 800 + 1e-6).all()  # 0,8 % de 100 000 $, tous stops touchés
    assert (-active["P&L ($)"] <= active["risque ($)"] + 1e-6).all()  # on ne perd jamais plus que le risque annoncé
    summary = portfolio.risk_summary(result, CFG)["valeur"]
    assert summary["journées au-delà de la limite"] == 0
    assert summary["pire journée (% capital)"] <= 0.8 + 1e-9


def test_realised_pnl_matches_trades(pred, result):
    dec = result["decisions"]
    taken = dec[dec["taken"]]
    gross = pred.loc[taken.index, "gross_r"]
    expected = (gross * taken["r_usd"] - taken["cost_usd"]).sum()
    assert result["days"]["P&L ($)"].sum() == pytest.approx(expected)


def test_monte_carlo_announcements_are_consistent(result):
    active = result["days"][result["days"]["pris"] > 0]
    for tag in ("corr", "indep"):
        assert active[f"{tag}_p_win"].between(0, 1).all()
        assert (active[f"{tag}_VaR"] <= active["risque ($)"] + 1e-6).all()  # VaR ≤ pire cas
        assert (active[f"{tag}_p_tail"] >= 0.05 - 1e-9).all()  # P(perte ≥ VaR 95 %) ≥ 5 % par construction
    # Même espérance avec ou sans corrélations (les marginales ne changent pas).
    assert active["corr_mean"].sum() == pytest.approx(active["indep_mean"].sum(), rel=0.05, abs=500)
    calib = portfolio.mc_calibration(result)
    assert list(calib.columns) == ["annoncé", "réalisé", "z", "jours"]
    assert len(calib) == 6
    assert np.isfinite(calib["z"]).all()


def test_no_look_ahead_in_risk_replay(pred, trades, bars):
    # Modifier les prix après une date ne change pas les décisions prises avant.
    cut = pred["date"].iloc[len(pred) // 2]
    future = {k: df.copy() for k, df in bars.items()}
    for df in future.values():
        later = df.index > cut
        df.loc[later, ["open", "close"]] = df.loc[later, ["open", "close"]] * 1.5
    before = pred[pred["date"] <= cut]
    a = portfolio.risk_backtest(before, trades, bars, CFG)["decisions"]
    b = portfolio.risk_backtest(before, trades, future, CFG)["decisions"]
    pd.testing.assert_frame_equal(a, b)


def test_report_has_risk_section(pred, result, tmp_path):
    text = write_report(pred, CFG, tmp_path, risk_result=result).read_text(encoding="utf-8")
    assert "## Risque : taille, limites et Monte Carlo (phase 5)" in text
    assert "Chaque soir, tous les setups sont candidats, classés" in text and "capital fixe 100 000 $" in text
    assert "Les limites de risque sont-elles respectées ?** Oui" in text
    assert "Le Monte Carlo annonce-t-il juste les mauvaises journées ?" in text
    assert "| corrélé — P(perte ≥ VaR 95 %) |" in text


def test_empty_pool():
    empty = portfolio.risk_backtest(pd.DataFrame(columns=["date", "block_start"]), pd.DataFrame(), {}, CFG)
    assert empty["days"].empty and empty["decisions"].empty
    assert portfolio.mc_calibration(empty).empty
