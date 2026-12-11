"""Point d'entrée : python -m edgescan {download,quality,scan,backtest,review}"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml

from . import backtest as bt
from . import data, portfolio, risk
from . import montecarlo as mc
from . import validation as val
from .backtest_report import write_report
from .dataset import build_dataset
from .features import compute_features
from .levels import daily_levels, describe_plan, trade_plan
from .model import BaselineModel, ProbModel, similar_trades, summarize_similar
from .quality import check_bars, to_markdown
from .setups import fr
from .storage import Store


def download(cfg: dict, source: str) -> None:
    """Télécharge (ou met à jour) les barres journalières, les enregistre et affiche un résumé."""
    bars = data.load_all(cfg["contracts"], source, raw_dir=cfg["paths"]["raw_data"])
    store = Store(cfg["paths"]["store"])
    for key, df in bars.items():
        store.write_bars(key, df)
        first, last = df.index[0], df.index[-1]
        print(f"{key:3} {len(df):5} barres  {first:%Y-%m-%d} → {last:%Y-%m-%d}  dernière clôture {df['close'].iloc[-1]:,.2f}")
    print(f"Enregistré dans {store.root}/")


def quality(cfg: dict, source: str) -> None:
    """Contrôle qualité de chaque contrat ; rapport affiché et écrit dans reports/data_quality.md."""
    bars = data.load_all(cfg["contracts"], source, raw_dir=cfg["paths"]["raw_data"])
    reports = [check_bars(df, key) for key, df in bars.items()]
    text = to_markdown(reports)
    out = Path(cfg["paths"]["reports"]) / "data_quality.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Rapport écrit dans {out}")


def scan(cfg: dict, source: str) -> None:
    """Setups détectés à la dernière clôture, puis le plan de la journée.

    Pour chaque setup : justification, plan, probabilités, facteurs, trades comparables, espérance
    nette (R et $), taille de position. Ensuite : sélection (seuils de config.yaml), limites de risque,
    et Monte Carlo corrélé du résultat de la journée pour les trades retenus.
    """
    bars = data.load_all(cfg["contracts"], source, raw_dir=cfg["paths"]["raw_data"])
    trades, tonight = build_dataset(bars, cfg)
    if tonight.empty:
        print("Aucun setup à la dernière clôture.")
        return

    model = ProbModel(cfg["model"]).fit(trades)
    baseline = BaselineModel().fit(trades).predict_proba(tonight)
    probs = model.predict_proba(tonight)
    factors = model.explain(tonight)
    engine = "fréquences historiques (trop peu de trades)" if model.uses_baseline_ else "gradient boosting calibré"
    print(f"Modèle : {engine}, appris sur {model.n_train_} trades passés.")

    # Espérance, taille, sélection et limites (phase 5).
    close_r = risk.close_r_table(trades)
    tonight = tonight.assign(cost_r=risk.cost_r(tonight, cfg))
    er = risk.expected_r(probs, tonight, close_r)
    sizes = risk.position_size(tonight, cfg)
    er_usd = risk.expected_usd(er, tonight["cost_r"], sizes)
    min_p, min_er = float(cfg["selection"]["min_prob_target"]), float(cfg["selection"]["min_expected_r"])
    eligible = (probs["p_target"] >= min_p) & (er >= min_er)
    corr = mc.correlation_matrix(mc.open_to_close_returns(bars), end=tonight["date"].max())
    candidates = tonight.join(probs).assign(er=er)
    decisions = risk.apply_limits(candidates[eligible], cfg, corr)

    for i, sig in tonight.iterrows():
        key, last = sig["symbol"], sig["date"]
        df = bars[key]
        plan = trade_plan(sig, daily_levels(df, compute_features(df)).loc[last])
        p, b, size = probs.loc[i], baseline.loc[i], sizes.loc[i]
        similar = summarize_similar(similar_trades(trades, sig))

        print(f"\n{key} — {sig['setup']} {sig['direction'].upper()}  (clôture du {last:%Y-%m-%d})")
        print(f"  Pourquoi    : {sig['reason']}")
        print(f"  Logique     : {sig['rationale']}")
        print(f"  Plan        : {describe_plan(plan, sig['direction'])}")
        print(
            f"  Probabilités: objectif {p['p_target']:.0%} · stop {p['p_stop']:.0%} · clôture {p['p_close']:.0%}"
            f"   (fréquence habituelle du setup : objectif {b['p_target']:.0%})"
        )
        if factors[i]:
            print("  Facteurs principaux (valeurs vues du côté du trade : > 0 = dans son sens) :")
        for f in factors[i]:
            arrow = "↑" if f["shap"] > 0 else "↓"
            print(f"    {arrow} {f['label']} = {fr(f['value'], 2)}")
        if similar["n"]:
            print(
                f"  {similar['n']} trades comparables : objectif {similar['freq_target']:.0%}, stop {similar['freq_stop']:.0%}, "
                f"clôture {similar['freq_close']:.0%}, R net moyen {fr(similar['mean_net_r'], 2)}"
            )
        if size["risk_usd"]:
            in_usd = f", soit {_usd(er_usd[i], signed=True)} pour {size['size']} (risque {_usd(size['risk_usd'])})"
        else:
            in_usd = f" ; taille : aucune (même 1 micro risquerait plus de {_usd(risk.risk_budget_usd(cfg))})"
        print(f"  Espérance   : {fr(er[i], 2, signed=True)} R net de frais" + in_usd)
        print(f"  Décision    : {_decision(i, p, er[i], min_p, min_er, decisions)}")

    _day_summary(cfg, trades, candidates, decisions, corr, close_r)
    print("\nVérifier d'abord le verdict du backtest (reports/backtest/report.md) :")
    print("une espérance annoncée n'est pas un avantage prouvé.")
    print("Outil d'aide à la décision, pas un conseil en investissement.")


def _usd(x: float, signed: bool = False) -> str:
    """Montant arrondi au dollar : « 1 234 $ », « +60 $ », « −89 $ »."""
    x = round(float(x))
    sign = "+" if signed and x > 0 else ""
    return f"{sign}{x:,} $".replace(",", " ").replace("-", "−")


def _decision(i, p: pd.Series, er: float, min_p: float, min_er: float, decisions: pd.DataFrame) -> str:
    if p["p_target"] < min_p:
        return f"non retenu : P(objectif) {p['p_target']:.0%} < {min_p:.0%}"
    if er < min_er:
        return f"non retenu : espérance {fr(er, 2, signed=True)} R < {fr(min_er, 2)} R"
    d = decisions.loc[i]
    if not d["taken"]:
        return f"non retenu : {d['reason']}"
    note = f" ({d['reason']})" if d["reason"] else ""
    return f"RETENU — {d['size']}, risque {_usd(d['risk_usd'])} ({fr(d['risk_pct'], 2)} % du capital){note}"


def _day_summary(cfg, trades, candidates, decisions, corr, close_r) -> None:
    taken = decisions.index[decisions["taken"]] if not decisions.empty else []
    if not len(taken):
        print("\nAucune opportunité ne passe les seuils et les limites : pas de trade (le droit de ne rien faire).")
        return
    picked = candidates.loc[taken].assign(
        close_r=risk.close_r_lookup(candidates.loc[taken], close_r),
        r_usd=decisions.loc[taken, "r_usd"],
        cost_usd=decisions.loc[taken, "cost_usd"],
    )
    mcfg = cfg.get("montecarlo", {})
    n_sims = int(mcfg.get("n_sims", 20000))
    dists = mc.close_distributions(trades, close_r)
    s = mc.summarize(mc.simulate_day(picked, corr, n_sims, int(mcfg.get("seed", 42)), dists), float(cfg["account"]["equity"]))
    worst = decisions.loc[taken, "risk_usd"].sum()
    sims = f"{n_sims:,}".replace(",", " ")
    print(f"\nJournée : {len(taken)} trade(s) retenu(s). Monte Carlo ({sims} simulations, corrélations sur 252 séances) :")
    print(f"  Espérance            : {_usd(s['espérance ($)'], signed=True)}")
    print(f"  P(journée gagnante)  : {s['P(journée gagnante)']:.0%}")
    print(f"  Perte à 95 %         : {_usd(s['perte à 95 % ($)'])} ({fr(s['perte à 95 % (% capital)'], 2)} % du capital)")
    print(f"  Perte moyenne au-delà: {_usd(s['perte moyenne au-delà ($)'])}")
    print(f"  Pire cas (tous stops): {_usd(worst)}  — limite du jour {_usd(risk.limits(cfg)['max_daily_loss'])}")


def backtest(cfg: dict, source: str, with_robustness: bool, final: bool = False) -> None:
    """Walk-forward sur l'historique de développement (ou, avec --final, sur l'échantillon réservé), puis rapport.

    Chaque configuration testée est inscrite au journal des essais (paths.trials) : c'est lui qui sert
    au Deflated Sharpe. L'échantillon réservé (validation.holdout_start) ne s'ouvre qu'une fois.
    """
    trials_path = cfg["paths"].get("trials", "docs/trials.csv")
    start = val.holdout_start(cfg)
    if final and start is None:
        print("Pas d'échantillon réservé dans config.yaml (validation.holdout_start).")
        return
    if final and val.holdout_opened(val.load_trials(trials_path)):
        print(f"L'échantillon réservé a déjà été ouvert (voir {trials_path}). Il ne se rouvre pas : ")
        print("une nouvelle idée devra être validée sur des données jamais vues (paper trading).")
        return

    bars = data.load_all(cfg["contracts"], source, raw_dir=cfg["paths"]["raw_data"])
    trades, _ = build_dataset(bars, cfg)
    dev, reserved = val.split_holdout(trades, start)
    if start is not None:
        print(f"Échantillon réservé à partir du {start:%Y-%m-%d} : {len(reserved)} trades mis de côté.")
    print(f"{len(trades) if final else len(dev)} trades labellisés. Walk-forward en cours (environ 1 min 30)…")
    pred = bt.walk_forward(trades if final else dev, cfg)
    if final:
        pred = pred[pred["entry_date"] >= start] if not pred.empty else pred
    if pred.empty:
        print("Pas assez d'historique pour un walk-forward.")
        return

    if final:
        val.record_trial(trials_path, val.trial_row(pred, bt.top_quintile(pred), cfg, "final", "échantillon réservé"))
        note = (
            f"**Ouverture unique de l'échantillon réservé** (trades entrés depuis le {start:%Y-%m-%d}). "
            "Le modèle est entraîné sur le passé de chaque bloc comme d'habitude ; aucun réglage ne doit suivre ce rapport."
        )
        risk_result = portfolio.risk_backtest(pred, trades, bars, cfg)
        out = Path(cfg["paths"]["reports"]) / "backtest_final"
        path = write_report(pred, cfg, out, title="Échantillon réservé", note=note, risk_result=risk_result)
        _print_verdicts(path)
        return

    log_variant = None
    if with_robustness:

        def log_variant(label: str, variant_cfg: dict, variant: pd.DataFrame) -> None:
            if not variant.empty:
                val.record_trial(trials_path, val.trial_row(variant, bt.top_quintile(variant), variant_cfg, "robustesse", label))

    trials = val.record_trial(trials_path, val.trial_row(pred, bt.top_quintile(pred), cfg, "dev", "config.yaml"))
    robust = None
    if with_robustness:
        print("Tests de robustesse en cours (6 walk-forwards de plus, environ 9 min)…")
        robust = bt.robustness(bars, pred, cfg, dev, on_variant=log_variant)
        trials = val.load_trials(trials_path)
    print("Système de risque rejoué sur l'historique (taille, limites, Monte Carlo)…")
    risk_result = portfolio.risk_backtest(pred, dev, bars, cfg)
    path = write_report(pred, cfg, Path(cfg["paths"]["reports"]) / "backtest", robust, trials, risk_result=risk_result)
    _print_verdicts(path)
    print(f"Journal des essais : {trials_path} ({len(val.dev_trials(trials))} essais).")


def _print_verdicts(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    print(text[text.index("## Verdicts") : text.index("## Qualité")].strip())
    print(f"\nRapport complet : {path}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="edgescan", description="EdgeScan — scanner de futures")
    p.add_argument("command", choices=["download", "quality", "scan", "backtest", "review"])
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", default="yfinance", choices=["yfinance", "csv", "synthetic"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--robustness", action="store_true", help="backtest : ajoute les tests de robustesse (plus long)")
    p.add_argument("--final", action="store_true", help="backtest : ouvre l'échantillon réservé (une seule fois)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if a.command == "download":
        download(cfg, a.source)
    elif a.command == "quality":
        quality(cfg, a.source)
    elif a.command == "scan":
        scan(cfg, a.source)
    elif a.command == "backtest":
        backtest(cfg, a.source, a.robustness, a.final)
    else:
        print(f"Commande '{a.command}' pas encore implémentée ({len(cfg['contracts'])} contrats configurés).")
