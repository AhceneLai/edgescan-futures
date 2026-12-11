"""Tests de la validation renforcée (4.6) : Deflated Sharpe, journal des essais, échantillon réservé, rolls."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from edgescan import validation as val

# --------------------------------------------------------------------------- Deflated Sharpe


def test_expected_max_sharpe_matches_simulation():
    assert val.expected_max_sharpe(0.01, 1) == 0.0
    assert val.expected_max_sharpe(0.0, 50) == 0.0
    rng = np.random.default_rng(0)
    sd, n = 0.05, 100
    simulated = rng.normal(0, sd, size=(20000, n)).max(axis=1).mean()
    assert val.expected_max_sharpe(sd**2, n) == pytest.approx(simulated, rel=0.03)
    assert val.expected_max_sharpe(sd**2, 1000) > val.expected_max_sharpe(sd**2, 10)


def test_probabilistic_sharpe():
    assert val.probabilistic_sharpe(0.0, 500, 0.0, 3.0) == pytest.approx(0.5)
    assert val.probabilistic_sharpe(0.1, 1000, 0.0, 3.0) > val.probabilistic_sharpe(0.1, 100, 0.0, 3.0)
    # Asymétrie négative et queues épaisses : moins de confiance pour le même Sharpe.
    assert val.probabilistic_sharpe(0.1, 500, -1.0, 8.0) < val.probabilistic_sharpe(0.1, 500, 0.0, 3.0)
    assert np.isnan(val.probabilistic_sharpe(0.1, 1, 0.0, 3.0))


def test_deflated_sharpe_penalises_many_trials():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.12, 1.0, size=2000))  # Sharpe ≈ 0,12 par trade, t ≈ 5
    sr = r.mean() / r.std()
    alone = val.deflated_sharpe(r, [sr])
    trials = list(rng.normal(0, 0.06, size=200)) + [sr]
    many = val.deflated_sharpe(r, trials)
    assert alone["seuil du hasard"] == 0
    assert alone["DSR"] > 0.95
    assert many["seuil du hasard"] > sr  # le hasard seul ferait aussi bien avec 200 essais
    assert many["DSR"] < 0.5
    assert many["essais"] == 201
    assert np.isnan(val.deflated_sharpe(pd.Series([1.0]), [])["DSR"])


# --------------------------------------------------------------------------- journal des essais

CFG = {
    "setups": {"nr7_breakout": {"stop_atr": 0.4, "target_atr": 0.8}},
    "model": {"min_train_samples": 400, "n_jobs": 2},
    "selection": {"min_prob_target": 0.3},
    "costs": {"commission_per_side": 2.5},
    "contracts": {"ES": {}, "NQ": {}},
    "paths": {"reports": "reports"},
}


def test_fingerprint_ignores_irrelevant_settings():
    base = val.config_fingerprint(CFG)
    assert val.config_fingerprint({**CFG, "paths": {"reports": "ailleurs"}}) == base
    assert val.config_fingerprint({**CFG, "model": {**CFG["model"], "n_jobs": 8}}) == base
    changed = {**CFG, "setups": {"nr7_breakout": {"stop_atr": 0.5, "target_atr": 0.8}}}
    assert val.config_fingerprint(changed) != base


def _pred(n=100, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {"entry_date": pd.bdate_range("2020-01-01", periods=n), "net_r": rng.normal(0, 1, n), "er_model": rng.normal(size=n)}
    )


def test_record_trial_upserts_by_config(tmp_path):
    path = tmp_path / "trials.csv"
    pred = _pred()
    top = pred["er_model"] > 0
    val.record_trial(path, val.trial_row(pred, top, CFG, "dev", "config"), today=date(2026, 1, 1))
    trials = val.record_trial(path, val.trial_row(pred, top, CFG, "dev", "config"), today=date(2026, 2, 1))
    assert len(trials) == 1  # même configuration relancée : pas un nouvel essai
    assert trials.loc[0, "first_run"] == "2026-01-01"
    assert trials.loc[0, "last_run"] == "2026-02-01"

    other = {**CFG, "selection": {"min_prob_target": 0.4}}
    val.record_trial(path, val.trial_row(pred, top, other, "robustesse", "variante"))
    trials = val.load_trials(path)
    assert len(val.dev_trials(trials)) == 2
    assert trials.loc[0, "sr_all"] == pytest.approx(pred["net_r"].mean() / pred["net_r"].std())
    assert trials.loc[0, "trades_top"] == top.sum()
    assert not val.holdout_opened(trials)
    trials = val.record_trial(path, val.trial_row(pred, top, CFG, "final", "réservé"))
    assert val.holdout_opened(trials)
    assert len(val.dev_trials(trials)) == 2  # l'ouverture du réservé n'est pas un essai de développement


# --------------------------------------------------------------------------- échantillon réservé


def test_split_holdout():
    trades = pd.DataFrame({"entry_date": pd.to_datetime(["2024-12-30", "2024-12-31", "2025-01-02", "2025-06-01"])})
    start = val.holdout_start({"validation": {"holdout_start": "2025-01-01"}})
    dev, reserved = val.split_holdout(trades, start)
    assert len(dev) == 2 and len(reserved) == 2
    assert dev["entry_date"].max() < start <= reserved["entry_date"].min()
    assert val.holdout_start({}) is None
    dev, reserved = val.split_holdout(trades, None)
    assert len(dev) == 4 and reserved.empty


# --------------------------------------------------------------------------- rolls


def test_expiry_dates_follow_cme_rules():
    es = val.expiry_dates("ES", "2024-01-01", "2024-12-31")
    assert list(es.strftime("%Y-%m-%d")) == ["2024-03-15", "2024-06-21", "2024-09-20", "2024-12-20"]
    cl = val.expiry_dates("CL", "2024-11-01", "2025-01-31")
    # CLZ24 : 25 nov. ouvré -> 3 jours avant ; CLF25 : 25 déc. férié -> 4 jours avant ; CLG25 : 25 janv. samedi.
    assert list(cl.strftime("%Y-%m-%d")) == ["2024-11-20", "2024-12-19", "2025-01-21"]
    gc = val.expiry_dates("GC", "2024-01-01", "2024-04-30")
    assert list(gc.strftime("%Y-%m-%d")) == ["2024-01-31", "2024-03-28"]  # 29 mars 2024 : Vendredi saint
    assert val.expiry_dates("ZZ", "2024-01-01", "2024-12-31").empty


def test_near_roll():
    window = val.roll_window_days("ES", "2024-03-01", "2024-03-31")
    assert pd.Timestamp("2024-03-08") in window  # 5 jours de cotation avant le 15
    assert pd.Timestamp("2024-03-19") in window  # 2 jours après
    assert pd.Timestamp("2024-03-07") not in window
    assert pd.Timestamp("2024-03-20") not in window
    trades = pd.DataFrame({"symbol": ["ES", "ES", "CL"], "date": pd.to_datetime(["2024-03-14", "2024-04-02", "2024-03-01"])})
    assert val.near_roll(trades).tolist() == [True, False, False]
    assert val.near_roll(trades.iloc[0:0]).empty
