"""Tests de la gestion du risque : taille de position avec micros (5.2) et limites de la journée (5.4)."""

import numpy as np
import pandas as pd
import pytest

from edgescan import risk
from edgescan.dataset import cost_per_contract

CFG = {
    "contracts": {
        "ES": {"multiplier": 50, "tick": 0.25, "micro": "MES"},
        "NQ": {"multiplier": 20, "tick": 0.25, "micro": "MNQ"},
        "CL": {"multiplier": 1000, "tick": 0.01},  # sans micro configuré
    },
    "micros": {
        "MES": {"multiplier": 5, "tick": 0.25, "commission_per_side": 0.85},
        "MNQ": {"multiplier": 2, "tick": 0.25, "commission_per_side": 0.85},
    },
    "costs": {"commission_per_side": 2.5, "slippage_ticks_per_side": 1},
    "account": {
        "equity": 100_000,
        "risk_per_trade_pct": 0.5,
        "max_trades_per_day": 3,
        "max_daily_loss_pct": 1.5,
        "max_correlated_risk_pct": 1.0,
        "correlation_threshold": 0.7,
    },
}
ES_COST = 2 * (2.5 + 0.25 * 50)  # 30 $ l'aller-retour
MES_COST = 2 * (0.85 + 0.25 * 5)  # 4,20 $
CORR = pd.DataFrame([[1.0, 0.9, 0.2], [0.9, 1.0, 0.2], [0.2, 0.2, 1.0]], index=["ES", "NQ", "CL"], columns=["ES", "NQ", "CL"])


def trade(symbol="ES", direction="long", stop_points=10.0, er=0.1, setup="nr7_breakout"):
    # stop_atr x atr = distance au stop en points
    return {"symbol": symbol, "direction": direction, "setup": setup, "stop_atr": 0.5, "atr": stop_points * 2, "er": er}


def frame(*trades):
    return pd.DataFrame(list(trades))


# --------------------------------------------------------------------------- frais et espérance


def test_micro_has_its_own_commission():
    assert cost_per_contract(CFG["contracts"]["ES"], CFG["costs"]) == ES_COST
    assert cost_per_contract(CFG["micros"]["MES"], CFG["costs"]) == pytest.approx(MES_COST)


def test_cost_r_matches_labelled_trades():
    t = frame(trade(stop_points=10))
    assert risk.cost_r(t, CFG).iloc[0] == pytest.approx(ES_COST / (10 * 50))


def test_expected_usd_uses_the_position_costs():
    t = frame(trade(stop_points=10))
    sizes = pd.DataFrame({"r_usd": [500.0], "cost_usd": [30.0]})
    c = risk.cost_r(t, CFG)
    # E[R] net = 0,1 ; brut = 0,1 + 0,06 ; E[$] = 0,16 x 500 - 30 = 50 = 0,1 x 500
    assert risk.expected_usd(pd.Series([0.1]), c, sizes).iloc[0] == pytest.approx(50.0)


# --------------------------------------------------------------------------- 5.2 taille


def test_switch_to_micros_when_one_standard_is_too_big():
    s = risk.position_size(frame(trade(stop_points=10)), CFG).iloc[0]
    # 1 ES = 10 x 50 + 30 = 530 $ > 500 $ ; 1 MES = 10 x 5 + 4,20 = 54,20 $ -> 9 MES
    assert (s["n_standard"], s["n_micro"]) == (0, 9)
    assert s["risk_usd"] == pytest.approx(9 * 54.2)
    assert s["size"] == "9 MES"
    assert s["risk_pct"] == pytest.approx(9 * 54.2 / 1000)


def test_standards_first_then_micros_fill_the_rest():
    s = risk.position_size(frame(trade(stop_points=10)), CFG, budget=1200).iloc[0]
    assert (s["n_standard"], s["n_micro"]) == (2, 2)  # 2 x 530 = 1060 ; reste 140 -> 2 MES
    assert s["size"] == "2 ES + 2 MES"
    assert s["point_value"] == 2 * 50 + 2 * 5
    assert s["r_usd"] == pytest.approx(10 * 110)
    assert s["cost_usd"] == pytest.approx(2 * ES_COST + 2 * MES_COST)


def test_no_trade_when_even_one_micro_is_too_big():
    s = risk.position_size(frame(trade(stop_points=200)), CFG).iloc[0]
    assert s["n_standard"] + s["n_micro"] == 0 and s["size"] == "aucun" and s["risk_usd"] == 0
    s = risk.position_size(frame(trade("CL", stop_points=0.6)), CFG).iloc[0]  # 600 + 40 $ > 500 $, pas de micro
    assert s["size"] == "aucun"


def test_risk_never_exceeds_budget():
    rng = np.random.default_rng(0)
    t = pd.DataFrame([trade(rng.choice(["ES", "NQ"]), stop_points=float(rng.uniform(0.5, 120))) for _ in range(300)])
    budgets = pd.Series(rng.uniform(0, 3000, len(t)))
    sizes = risk.position_size(t, CFG, budget=budgets)
    assert (sizes["risk_usd"] <= budgets + 1e-9).all()
    # Et on ne laisse pas de place pour un micro de plus.
    micro = t["symbol"].map({"ES": "MES", "NQ": "MNQ"}).map(CFG["micros"])
    micro_risk = t["stop_atr"] * t["atr"] * micro.map(lambda m: m["multiplier"]) + micro.map(
        lambda m: cost_per_contract(m, CFG["costs"])
    )
    assert (budgets - sizes["risk_usd"] < micro_risk).all()


# --------------------------------------------------------------------------- 5.4 limites


def test_max_trades_per_day_keeps_the_best():
    cands = frame(*(trade(s, er=e) for s, e in [("ES", 0.1), ("NQ", 0.3), ("CL", 0.2), ("ES", 0.4)]))
    cfg = {**CFG, "account": {**CFG["account"], "max_correlated_risk_pct": 10, "max_daily_loss_pct": 10}}
    cands.loc[cands["symbol"] == "CL", "atr"] = 0.4  # 0,20 $ de stop : 200 + 25 $ de frais par CL
    dec = risk.apply_limits(cands, cfg, CORR)
    assert dec["taken"].tolist() == [False, True, True, True]
    assert dec.loc[0, "reason"] == "déjà 3 trades aujourd'hui"


def test_opposite_position_on_same_contract_is_refused():
    dec = risk.apply_limits(frame(trade("ES", "long", er=0.3), trade("ES", "short", er=0.2)), CFG, CORR)
    assert dec["taken"].tolist() == [True, False]
    assert dec.loc[1, "reason"] == "position opposée déjà prise sur ES"


def test_correlated_positions_share_one_budget():
    # ES long puis NQ long : corrélés à 0,9 -> 1 % au total, le second est réduit à ~500 $.
    cfg = {**CFG, "account": {**CFG["account"], "max_correlated_risk_pct": 0.75}}
    dec = risk.apply_limits(frame(trade("ES", er=0.3), trade("NQ", stop_points=40, er=0.2)), cfg, CORR)
    assert dec["taken"].all()
    assert dec["risk_usd"].sum() <= 750 + 1e-9
    assert dec.loc[1, "reason"] == "réduit : risque corrélé"
    # ES long + NQ short : ils se couvrent, pas de réduction.
    dec = risk.apply_limits(frame(trade("ES", er=0.3), trade("NQ", "short", stop_points=40, er=0.2)), cfg, CORR)
    assert dec["taken"].all() and dec.loc[1, "reason"] == ""


def test_daily_loss_limit_counts_realised_losses():
    cands = frame(trade("ES", er=0.3), trade("CL", er=0.2))
    cands.loc[1, "atr"] = 0.4
    dec = risk.apply_limits(cands, CFG, CORR, day_pnl_usd=-1200)  # il reste 300 $ sur 1 500 $
    assert dec["risk_usd"].sum() <= 300 + 1e-9
    assert dec.loc[0, "reason"] == "réduit : perte max du jour"
    dec = risk.apply_limits(cands, CFG, CORR, day_pnl_usd=-1500)
    assert not dec["taken"].any()
    assert set(dec["reason"]) == {"perte max du jour atteinte"}
    gain = risk.apply_limits(cands, CFG, CORR, day_pnl_usd=+5000)  # un gain n'augmente pas le risque permis
    assert gain["risk_usd"].sum() == pytest.approx(risk.apply_limits(cands, CFG, CORR)["risk_usd"].sum())


def test_limits_always_hold():
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(1, 7))
        cands = frame(
            *(
                trade(
                    str(rng.choice(["ES", "NQ"])),
                    str(rng.choice(["long", "short"])),
                    float(rng.uniform(2, 60)),
                    float(rng.normal()),
                )
                for _ in range(n)
            )
        )
        day_pnl = float(rng.uniform(-1000, 0))
        dec = risk.apply_limits(cands, CFG, CORR, day_pnl_usd=day_pnl)
        taken = dec[dec["taken"]]
        assert len(taken) <= 3
        assert (taken["risk_usd"] <= 500 + 1e-9).all()
        assert taken["risk_usd"].sum() <= 1500 + day_pnl + 1e-9
        assert (taken["n_standard"] + taken["n_micro"] > 0).all()
        assert (dec.loc[~dec["taken"], "risk_usd"] == 0).all()
        picked = cands[dec["taken"]]
        assert not picked.groupby("symbol")["direction"].nunique().gt(1).any()


def test_no_candidate():
    dec = risk.apply_limits(frame(trade()).iloc[0:0], CFG, CORR)
    assert dec.empty
