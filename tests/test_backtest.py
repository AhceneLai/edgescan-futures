"""Tests du walk-forward (4.1), des métriques (4.2), de la sélection (4.3), de la robustesse (4.4),
du rapport (4.5) et de l'espérance nette (risk.py)."""

import numpy as np
import pandas as pd
import pytest

from edgescan import backtest as bt
from edgescan.backtest_report import write_report
from edgescan.dataset import build_dataset
from edgescan.model import PROBA_COLUMNS
from edgescan.risk import close_r_table, expected_r
from edgescan.synthetic import make_synthetic

CFG = {
    "contracts": {"ES": {"multiplier": 50, "tick": 0.25}, "NQ": {"multiplier": 20, "tick": 0.25}},
    "costs": {"commission_per_side": 2.5, "slippage_ticks_per_side": 1},
    "setups": {
        "trend_pullback": {"stop_atr": 0.5, "target_atr": 0.75},
        "donchian_breakout": {"stop_atr": 0.5, "target_atr": 1.0},
        "nr7_breakout": {"stop_atr": 0.4, "target_atr": 0.8},
        "bollinger_reversion": {"stop_atr": 0.5, "target_atr": 0.5},
    },
    "model": {"min_train_samples": 300, "retrain_every_days": 126, "calibration_folds": 3, "random_state": 0, "n_jobs": 1},
    "selection": {"min_prob_target": 0.2, "min_expected_r": 0.0},
}


@pytest.fixture(scope="module")
def bars():
    return {k: make_synthetic(k, n_days=1300, seed=2) for k in CFG["contracts"]}


@pytest.fixture(scope="module")
def trades(bars):
    return build_dataset(bars, CFG)[0]


@pytest.fixture(scope="module")
def pred(trades):
    return bt.walk_forward(trades, CFG)


# --------------------------------------------------------------------------- 4.1


def test_walk_forward_never_trains_on_the_future(pred):
    assert not pred.empty
    assert (pred["train_end"] < pred["block_start"]).all()
    assert (pred["entry_date"] >= pred["block_start"]).all()
    assert (pred["n_train"] >= CFG["model"]["min_train_samples"]).all()


def test_each_trade_predicted_once_after_warmup(trades, pred):
    assert pred[["date", "symbol", "setup", "direction"]].duplicated().sum() == 0
    testable = trades[trades["entry_date"] >= pred["block_start"].min()]
    assert len(pred) == len(testable)


def test_predictions_are_probabilities(pred):
    for cols in (PROBA_COLUMNS, bt.BASELINE_COLUMNS, bt.NAIVE_COLUMNS):
        assert np.allclose(pred[cols].sum(axis=1), 1)
    assert pred["er_model"].notna().all()


def test_training_grows_block_after_block(pred):
    sizes = pred.groupby("block_start")["n_train"].first()
    assert sizes.is_monotonic_increasing
    assert sizes.index.to_series().diff().dropna().dt.days.min() > 100  # ~126 jours de cotation


def test_not_enough_history_gives_no_prediction(trades):
    cfg = {**CFG, "model": {**CFG["model"], "min_train_samples": len(trades) + 1}}
    assert bt.walk_forward(trades, cfg).empty


# --------------------------------------------------------------------------- 4.2


def test_brier():
    outcome = pd.Series(["target", "stop"])
    perfect = np.array([[0, 0, 1], [1, 0, 0]], dtype=float)  # colonnes : stop, close, target
    assert bt.brier(perfect, outcome) == 0
    assert bt.brier(np.full((2, 3), 1 / 3), outcome) == pytest.approx(2 / 3)


def test_max_drawdown():
    daily = pd.Series([1.0, 2.0, -4.0, 1.0, 3.0])  # cumul : 1, 3, -1, 0, 3
    assert bt.max_drawdown(daily) == 4.0
    assert bt.max_drawdown(pd.Series([-1.0, -1.0])) == 2.0
    assert bt.max_drawdown(pd.Series(dtype=float)) == 0.0


def test_trade_stats():
    dates = pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-07-01"])
    trades = pd.DataFrame({"entry_date": dates, "net_r": [1.5, -1.0, -1.0, 0.5]})
    s = bt.trade_stats(trades)
    assert s["trades"] == 4
    assert s["gagnants"] == 0.5
    assert s["espérance (R)"] == 0.0
    assert s["profit factor"] == 1.0
    assert s["drawdown max (R)"] == 1.0  # par jour : +0,5, -1, +0,5
    assert np.isnan(s["t-stat"])  # 4 trades : pas de t-stat
    assert bt.trade_stats(trades.iloc[0:0]) == {"trades": 0}
    many = pd.DataFrame({"entry_date": pd.bdate_range("2024-01-01", periods=40), "net_r": [1.0, -0.5] * 20})
    assert bt.trade_stats(many)["t-stat"] == pytest.approx(0.25 / (many["net_r"].std() / np.sqrt(40)))


def test_calibration_table():
    p = pd.Series([0.05, 0.05, 0.12, 0.12, 0.35])
    hit = pd.Series([0, 0, 1, 0, 1])
    t = bt.calibration_table(p, hit)
    assert list(t.index) == ["0%–10%", "10%–15%", "30%–40%"]
    assert t.loc["10%–15%", "réel"] == 0.5
    assert t["n"].sum() == 5


# --------------------------------------------------------------------------- 4.3


def test_selections():
    pred = pd.DataFrame(
        {"p_target": [0.4, 0.4, 0.1], "er_model": [0.2, 0.0, 0.5], "b_target": [0.5, 0.1, 0.5], "er_baseline": [0.1, 0.1, 0.1]}
    )
    cfg = {"selection": {"min_prob_target": 0.3, "min_expected_r": 0.1}}
    sel = bt.selections(pred, cfg)
    assert sel["tout prendre"].tolist() == [True, True, True]
    assert sel["sélection modèle"].tolist() == [True, False, False]
    assert sel["sélection fréquences"].tolist() == [True, False, True]
    assert bt.selections(pred, cfg, er_shift=0.15)["sélection modèle"].tolist() == [False, False, False]


def test_quintiles_rank_by_announced_value():
    rng = np.random.default_rng(0)
    er = rng.normal(size=1000)
    pred = pd.DataFrame({"er_model": er, "net_r": er + rng.normal(scale=0.5, size=1000), "outcome": "close"})
    q = bt.quintiles(pred)
    assert len(q) == 5
    assert q["réel"].is_monotonic_increasing
    assert q["trades"].sum() == 1000


# --------------------------------------------------------------------------- 4.4


def test_scale_setups_does_not_touch_original():
    scaled = bt.scale_setups(CFG, stop=1.2)
    assert scaled["setups"]["nr7_breakout"]["stop_atr"] == pytest.approx(0.48)
    assert scaled["setups"]["nr7_breakout"]["target_atr"] == 0.8
    assert CFG["setups"]["nr7_breakout"]["stop_atr"] == 0.4


def test_block_grid_is_anchored_to_the_calendar(trades):
    # Retirer les premiers trades (données mises à jour, début d'historique différent) ne décale pas la grille.
    every, min_train = 126, 300
    full = bt.block_starts(trades, every, min_train)
    trimmed = bt.block_starts(trades.iloc[5:].reset_index(drop=True), every, min_train)
    assert set(trimmed) <= set(full)
    shifted = bt.block_starts(trades, every, min_train, offset=21)
    assert not set(shifted) & set(full)


def test_robustness(bars, trades, pred):
    seen = []
    robust = bt.robustness(bars, pred, CFG, trades, on_variant=lambda label, cfg, variant: seen.append((label, len(variant))))
    assert [label for label, _ in seen] == ["stop -20 %", "stop +20 %", "objectif -20 %", "objectif +20 %"]
    assert all(n > 0 for _, n in seen)
    shifts = robust["dates de réentraînement décalées"]
    assert list(shifts.index) == ["décalage 0 j", "décalage 21 j", "décalage 42 j"]
    assert {"frais doublés", "paramètres ±20 %", "par année (tout prendre)", "par contrat (tout prendre)"} <= set(robust)
    assert shifts.loc["décalage 0 j", "Brier modèle"] == pytest.approx(bt.brier_scores(pred)["modèle"])
    doubled = robust["frais doublés"].loc["tout prendre", "espérance (R)"]
    assert doubled == pytest.approx(pred["net_r"].mean() - pred["cost_r"].mean())
    assert list(robust["paramètres ±20 %"].index) == ["stop -20 %", "stop +20 %", "objectif -20 %", "objectif +20 %"]
    assert set(robust["par contrat (tout prendre)"].index) == {"ES", "NQ"}


# --------------------------------------------------------------------------- 4.5


def test_report_files(pred, tmp_path):
    path = write_report(pred, CFG, tmp_path)
    text = path.read_text(encoding="utf-8")
    for name in ("equity.png", "calibration.png", "quintiles.png", "predictions.csv"):
        assert (tmp_path / name).stat().st_size > 1000
    assert "## Verdicts" in text
    assert "Le modèle bat-il les fréquences par setup ?" in text
    assert "| fréquence globale |" in text
    assert "## Tests multiples" in text and "## Données : rolls et trades ambigus" in text
    assert "| meilleur quintile — hors fenêtres de roll |" in text


def test_report_deflated_sharpe_uses_trial_log(pred, tmp_path):
    from edgescan import validation as val

    log = tmp_path / "trials.csv"
    val.record_trial(log, val.trial_row(pred, bt.top_quintile(pred), CFG, "dev", "config"))
    trials = val.load_trials(log)
    path = write_report(pred, CFG, tmp_path, trials=trials, title="Essai", note="Note de test.")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Essai\n\nNote de test.")
    assert "Avantage une fois corrigé du nombre d'essais" in text
    assert "1 essai(s) au journal" in text
    assert len(pd.read_csv(tmp_path / "predictions.csv")) == len(pred)


# --------------------------------------------------------------------------- espérance (risk.py)


def test_expected_r_formula():
    trades = pd.DataFrame({"setup": ["a"], "direction": ["long"], "stop_atr": [0.5], "target_atr": [1.0], "cost_r": [0.05]})
    probs = pd.DataFrame({"p_target": [0.4], "p_stop": [0.4], "p_close": [0.2]})
    close_r = pd.Series([0.3], index=pd.MultiIndex.from_tuples([("a", "long")], names=["setup", "direction"]))
    # 0,4 x 2 R - 0,4 x 1 R + 0,2 x 0,3 R - 0,05 R
    assert expected_r(probs, trades, close_r).iloc[0] == pytest.approx(0.8 - 0.4 + 0.06 - 0.05)
    assert expected_r(probs, trades, close_r.iloc[0:0]).iloc[0] == pytest.approx(0.8 - 0.4 - 0.05)  # inconnu : 0


def test_close_r_table_is_shrunk_towards_zero():
    trades = pd.DataFrame({"setup": "a", "direction": "long", "outcome": ["close"] * 20 + ["stop"], "gross_r": [0.5] * 20 + [-1]})
    table = close_r_table(trades)
    assert table[("a", "long")] == pytest.approx(0.5 * 20 / 40)  # 20 exemples + 20 de lissage
