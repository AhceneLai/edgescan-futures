"""Tests du Monte Carlo corrélé de la journée (5.3)."""

import numpy as np
import pandas as pd
import pytest

from edgescan import montecarlo as mc


def picked(*rows):
    base = {
        "setup": "nr7_breakout",
        "stop_atr": 0.5,
        "target_atr": 1.0,  # objectif = 2 R
        "p_stop": 0.4,
        "p_close": 0.3,
        "p_target": 0.3,
        "close_r": 0.1,
        "r_usd": 500.0,
        "cost_usd": 30.0,
    }
    return pd.DataFrame([{**base, **r} for r in rows])


CORR = pd.DataFrame([[1.0, 0.9], [0.9, 1.0]], index=["ES", "NQ"], columns=["ES", "NQ"])

# --------------------------------------------------------------------------- corrélations


def test_correlation_matrix_uses_only_the_past():
    rng = np.random.default_rng(0)
    common = rng.normal(size=600)
    idx = pd.bdate_range("2020-01-01", periods=600)
    returns = pd.DataFrame({"ES": common + 0.3 * rng.normal(size=600), "CL": rng.normal(size=600)}, index=idx)
    returns["NQ"] = common + 0.3 * rng.normal(size=600)
    end = idx[400]
    c = mc.correlation_matrix(returns, end=end)
    assert c.loc["ES", "NQ"] == pytest.approx(1 / 1.09, abs=0.05)
    assert abs(c.loc["ES", "CL"]) < 0.15
    future = returns.copy()
    future.loc[future.index > end] = 99.0  # le futur change : les corrélations du soir ne bougent pas
    pd.testing.assert_frame_equal(mc.correlation_matrix(future, end=end), c)


def test_correlation_matrix_without_enough_history_is_zero():
    idx = pd.bdate_range("2020-01-01", periods=30)
    returns = pd.DataFrame({"ES": np.arange(30.0), "NQ": np.arange(30.0) ** 2}, index=idx)
    c = mc.correlation_matrix(returns)
    assert c.loc["ES", "NQ"] == 0.0 and c.loc["ES", "ES"] == 1.0


def test_nearest_psd():
    bad = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])  # impossible
    fixed = mc.nearest_psd(bad)
    assert np.linalg.eigvalsh(fixed).min() > -1e-10
    assert np.allclose(np.diag(fixed), 1)
    assert np.allclose(fixed, fixed.T)


def test_trade_correlation_follows_directions():
    t = picked(
        {"symbol": "ES", "direction": "long"}, {"symbol": "NQ", "direction": "short"}, {"symbol": "ES", "direction": "long"}
    )
    rho = mc.trade_correlation(t, CORR)
    assert rho[0, 1] == pytest.approx(-0.9, abs=1e-6)  # achat ES / vente NQ : se compensent
    assert rho[0, 2] == pytest.approx(1.0)  # même contrat, même sens
    assert rho[1, 2] == pytest.approx(-0.9, abs=1e-6)


# --------------------------------------------------------------------------- simulation


def test_single_trade_matches_model_probabilities_and_expectation():
    t = picked({"symbol": "ES", "direction": "long"})
    pnl = mc.simulate_day(t, CORR, n_sims=200_000, seed=1)
    stop, target = -500 - 30, 2 * 500 - 30
    assert np.isclose(pnl, stop).mean() == pytest.approx(0.4, abs=0.005)
    assert np.isclose(pnl, target).mean() == pytest.approx(0.3, abs=0.005)
    expected = (0.3 * 2 - 0.4 + 0.3 * 0.1) * 500 - 30
    assert pnl.mean() == pytest.approx(expected, abs=3)


def test_close_distribution_keeps_the_mean_and_bounds():
    history = pd.DataFrame(
        {"setup": "nr7_breakout", "direction": "long", "outcome": "close", "gross_r": np.linspace(-0.9, 1.5, 50)}
    )
    close_r = pd.Series({("nr7_breakout", "long"): 0.1})
    dists = mc.close_distributions(history, close_r)
    assert dists[("nr7_breakout", "long")].mean() == pytest.approx(0.1)
    t = picked({"symbol": "ES", "direction": "long"})
    pnl = mc.simulate_day(t, CORR, n_sims=200_000, seed=2, close_dists=dists)
    expected = (0.3 * 2 - 0.4 + 0.3 * 0.1) * 500 - 30
    assert pnl.mean() == pytest.approx(expected, abs=4)
    closes = pnl[~np.isclose(pnl, -530) & ~np.isclose(pnl, 970)]
    assert closes.std() > 100  # les sorties à la clôture sont dispersées, pas une valeur unique
    assert closes.min() >= -530 and closes.max() <= 970
    # Trop peu d'exemples : pas de distribution, on garde la moyenne.
    assert mc.close_distributions(history.head(10), close_r) == {}


def test_correlation_widens_the_bad_days():
    two_longs = picked({"symbol": "ES", "direction": "long"}, {"symbol": "NQ", "direction": "long"})
    hedge = picked({"symbol": "ES", "direction": "long"}, {"symbol": "NQ", "direction": "short"})
    corr = mc.summarize(mc.simulate_day(two_longs, CORR, 100_000, seed=3))
    indep = mc.summarize(mc.simulate_day(two_longs, CORR, 100_000, seed=3, independent=True))
    hedged = mc.summarize(mc.simulate_day(hedge, CORR, 100_000, seed=3))
    both_stops = 2 * 530
    assert corr["perte à 95 % ($)"] == pytest.approx(both_stops)
    assert corr["écart-type ($)"] > indep["écart-type ($)"] > hedged["écart-type ($)"]
    assert corr["espérance ($)"] == pytest.approx(indep["espérance ($)"], abs=10)  # même espérance
    p_both = (mc.simulate_day(two_longs, CORR, 100_000, seed=4) <= -both_stops + 0.01).mean()
    assert p_both > 0.3 > 0.4 * 0.4  # bien plus fréquent que si les trades étaient indépendants


def test_same_contract_same_direction_move_together():
    t = picked({"symbol": "ES", "direction": "long"}, {"symbol": "ES", "direction": "long", "r_usd": 1000.0})
    pnl = mc.simulate_day(t, None, 20_000, seed=5)
    assert set(np.round(pnl, 6)) <= {-530 - 1030, 970 + 1970, round(0.1 * 500 - 30 + 0.1 * 1000 - 30, 6)}


def test_reproducible_and_empty():
    t = picked({"symbol": "ES", "direction": "long"})
    assert np.array_equal(mc.simulate_day(t, CORR, 1000, seed=7), mc.simulate_day(t, CORR, 1000, seed=7))
    assert np.array_equal(mc.simulate_day(t.iloc[0:0], CORR, 10), np.zeros(10))


def test_summarize():
    pnl = np.concatenate([np.full(90, 100.0), np.full(10, -500.0)])
    s = mc.summarize(pnl, equity=100_000)
    assert s["espérance ($)"] == pytest.approx(40)
    assert s["P(journée gagnante)"] == 0.9
    assert s["perte à 95 % ($)"] == 500
    assert s["perte moyenne au-delà ($)"] == 500
    assert s["pire cas simulé ($)"] == 500
    assert s["P(perte ≥ VaR)"] == 0.1
    assert s["perte à 95 % (% capital)"] == pytest.approx(0.5)
