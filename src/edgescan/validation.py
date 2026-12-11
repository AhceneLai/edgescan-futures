"""Validation renforcée (4.6) : tests multiples, échantillon réservé et fenêtres de roll.

Tests multiples
    Chaque configuration backtestée est un « essai », enregistré dans le journal des essais
    (docs/trials.csv, versionné). Le meilleur de N essais est biaisé vers le haut même sans aucun
    avantage : le Deflated Sharpe Ratio (Bailey & López de Prado, 2014) donne la probabilité que le
    vrai Sharpe soit positif, une fois retiré ce que le hasard seul aurait produit avec N essais.

Échantillon réservé
    Les trades entrés à partir de `validation.holdout_start` ne servent à aucun réglage. Le backtest
    normal s'arrête avant ; `edgescan backtest --final` les ouvre une seule fois.

Rolls
    Les séries continues Yahoo (ES=F, …) passent d'une échéance à la suivante sans ajustement : le jour
    du changement, le prix saute de l'écart entre les deux contrats. Ce saut fausse les rendements,
    les gaps et les canaux, et peut créer de faux signaux. Sans données par échéance (tâche 1.3), on
    repère les fenêtres où un roll est probable (calendrier d'échéances CME) et on vérifie que les
    conclusions tiennent sans les signaux qui y tombent.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .sessions import trading_days

EULER_GAMMA = 0.5772156649
DSR_THRESHOLD = 0.95

# --------------------------------------------------------------------------- Deflated Sharpe


def expected_max_sharpe(var_sr: float, n_trials: int) -> float:
    """Sharpe maximal attendu parmi `n_trials` essais sans aucun avantage (vrai Sharpe = 0).

    var_sr : variance des Sharpe observés entre les essais. Un seul essai : 0 (pas de sélection).
    """
    if n_trials < 2 or not var_sr > 0:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(var_sr) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def probabilistic_sharpe(sr: float, n: int, skew: float, kurt: float, sr0: float = 0.0) -> float:
    """P(vrai Sharpe > sr0) sachant le Sharpe observé `sr` sur `n` observations.

    sr et sr0 sont par observation (ici par trade, non annualisés). kurt est la kurtosis brute
    (3 pour une loi normale) : les queues épaisses et l'asymétrie négative rendent le Sharpe moins sûr.
    """
    if n < 2:
        return float("nan")
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if not denom > 0:
        return float("nan")
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(n - 1) / np.sqrt(denom)))


def deflated_sharpe(r: pd.Series, trial_srs: pd.Series | list[float]) -> dict[str, float]:
    """Deflated Sharpe d'une série de R par trade, jugée contre tous les essais du journal.

    trial_srs : Sharpe par trade de chaque essai (celui-ci compris).
    """
    r = pd.Series(r, dtype=float).dropna()
    srs = pd.Series(trial_srs, dtype=float).dropna()
    n_trials = max(len(srs), 1)
    if len(r) < 2 or not r.std() > 0:
        return {"trades": len(r), "Sharpe/trade": np.nan, "seuil du hasard": np.nan, "DSR": np.nan, "essais": n_trials}
    sr = float(r.mean() / r.std())
    sr0 = expected_max_sharpe(float(srs.var()) if len(srs) > 1 else 0.0, n_trials)
    dsr = probabilistic_sharpe(sr, len(r), float(stats.skew(r)), float(stats.kurtosis(r, fisher=False)), sr0)
    return {"trades": len(r), "Sharpe/trade": sr, "seuil du hasard": sr0, "DSR": dsr, "essais": n_trials}


# --------------------------------------------------------------------------- journal des essais

TRIAL_COLUMNS = [
    "fingerprint",
    "kind",
    "label",
    "first_run",
    "last_run",
    "data_end",
    "trades",
    "sr_all",
    "t_all",
    "trades_top",
    "sr_top",
    "t_top",
]
DEV_KINDS = ("dev", "robustesse")  # comptent comme essais ; « final » = ouverture de l'échantillon réservé


def config_fingerprint(cfg: dict) -> str:
    """Empreinte des réglages qui changent les trades ou leurs prédictions (pas les chemins, alertes, …)."""
    model = {k: v for k, v in cfg.get("model", {}).items() if k != "n_jobs"}
    relevant = {
        "setups": cfg.get("setups"),
        "model": model,
        "selection": cfg.get("selection"),
        "costs": cfg.get("costs"),
        "contracts": sorted(cfg.get("contracts", {})),
        "validation": cfg.get("validation"),
    }
    return hashlib.sha1(json.dumps(relevant, sort_keys=True, default=str).encode()).hexdigest()[:10]


def trial_row(pred: pd.DataFrame, top: pd.Series, cfg: dict, kind: str, label: str) -> dict:
    """Résumé d'un essai : Sharpe par trade de « tout prendre » et du meilleur quintile."""

    def sr_t(r: pd.Series) -> tuple[float, float]:
        if len(r) < 2 or not r.std() > 0:
            return np.nan, np.nan
        sr = r.mean() / r.std()
        return float(sr), float(sr * np.sqrt(len(r)))

    sr_all, t_all = sr_t(pred["net_r"])
    sr_top, t_top = sr_t(pred.loc[top, "net_r"])
    return {
        "fingerprint": config_fingerprint(cfg),
        "kind": kind,
        "label": label,
        "data_end": f"{pred['entry_date'].max():%Y-%m-%d}",
        "trades": len(pred),
        "sr_all": sr_all,
        "t_all": t_all,
        "trades_top": int(top.sum()),
        "sr_top": sr_top,
        "t_top": t_top,
    }


def load_trials(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=TRIAL_COLUMNS)
    return pd.read_csv(path, dtype={"fingerprint": str})


def record_trial(path: str | Path, row: dict, today: date | None = None) -> pd.DataFrame:
    """Ajoute l'essai au journal, ou le met à jour si la même configuration a déjà été testée.

    Relancer la même configuration (par exemple sur des données plus récentes) n'est pas un nouvel
    essai ; changer un seul réglage en est un. Le journal ne rétrécit jamais.
    """
    path = Path(path)
    trials = load_trials(path)
    day = f"{today or date.today():%Y-%m-%d}"
    same = (trials["fingerprint"] == row["fingerprint"]) & (trials["kind"] == row["kind"])
    if same.any():
        i = trials.index[same][0]
        for k, v in row.items():
            trials.loc[i, k] = v
        trials.loc[i, "last_run"] = day
    else:
        new = pd.DataFrame([{**row, "first_run": day, "last_run": day}])
        trials = new if trials.empty else pd.concat([trials, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    trials[TRIAL_COLUMNS].to_csv(path, index=False)
    return trials


def dev_trials(trials: pd.DataFrame) -> pd.DataFrame:
    return trials[trials["kind"].isin(DEV_KINDS)]


def holdout_opened(trials: pd.DataFrame) -> bool:
    return bool((trials["kind"] == "final").any())


# --------------------------------------------------------------------------- échantillon réservé


def holdout_start(cfg: dict) -> pd.Timestamp | None:
    start = cfg.get("validation", {}).get("holdout_start")
    return pd.Timestamp(start) if start else None


def split_holdout(trades: pd.DataFrame, start: pd.Timestamp | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(trades de développement, trades réservés), coupés sur la date d'entrée."""
    if start is None or trades.empty:
        return trades, trades.iloc[0:0]
    reserved = trades["entry_date"] >= start
    return trades[~reserved], trades[reserved]


# --------------------------------------------------------------------------- rolls

ROLL_DAYS_BEFORE = 5  # jours de cotation avant l'échéance où le roll peut déjà avoir eu lieu
ROLL_DAYS_AFTER = 2  # et après (Yahoo change parfois de contrat le lendemain)


def _on_or_before(d: pd.Timestamp, days: pd.DatetimeIndex) -> pd.Timestamp:
    return days[days <= d][-1]


def expiry_dates(key: str, start, end) -> pd.DatetimeIndex:
    """Dates d'échéance (ou de roll habituel) du contrat de tête, règles CME, entre start et end.

    ES, NQ : 3e vendredi de mars, juin, septembre, décembre.
    CL     : chaque mois, 3 jours ouvrés avant le 25 (4 si le 25 n'est pas ouvré) du mois précédant la livraison.
    GC     : dernier jour ouvré des mois précédant les mois actifs (février, avril, juin, août, octobre,
             décembre), juste avant le premier avis de livraison, quand le volume change de contrat.
    Les jours ouvrés suivent le calendrier de sessions.py (approximation des jours fériés CME).
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    days = trading_days(start - pd.Timedelta(days=40), end + pd.Timedelta(days=40))
    months = pd.period_range(start - pd.Timedelta(days=31), end + pd.Timedelta(days=31), freq="M")
    out = []
    for m in months:
        if key in ("ES", "NQ", "MES", "MNQ"):
            if m.month % 3:
                continue
            fridays = pd.date_range(m.start_time, m.end_time.normalize(), freq="W-FRI")
            out.append(_on_or_before(fridays[2], days))
        elif key in ("CL", "MCL"):
            d25 = pd.Timestamp(year=m.year, month=m.month, day=25)
            before = days[days < d25]
            out.append(before[-3] if d25 in days else before[-4])
        elif key in ("GC", "MGC"):
            if m.month % 2 == 0:
                continue
            out.append(_on_or_before(m.end_time.normalize(), days))
    expiries = pd.DatetimeIndex(out)
    return expiries[(expiries >= start) & (expiries <= end)]


def roll_window_days(key: str, start, end, before: int = ROLL_DAYS_BEFORE, after: int = ROLL_DAYS_AFTER) -> pd.DatetimeIndex:
    """Jours de cotation où un roll de la série continue est probable."""
    pad = pd.Timedelta(days=20)
    days = trading_days(pd.Timestamp(start) - pad, pd.Timestamp(end) + pad)
    window = set()
    for e in expiry_dates(key, pd.Timestamp(start) - pad, pd.Timestamp(end) + pad):
        i = days.get_loc(e)
        window.update(days[max(i - before, 0) : i + after + 1])
    return pd.DatetimeIndex(sorted(window))


def near_roll(trades: pd.DataFrame) -> pd.Series:
    """True si la date du signal tombe dans une fenêtre de roll de son contrat."""
    out = pd.Series(False, index=trades.index)
    if trades.empty:
        return out
    for key, group in trades.groupby("symbol"):
        window = roll_window_days(key, group["date"].min(), group["date"].max())
        out[group.index] = group["date"].isin(window).to_numpy()
    return out
