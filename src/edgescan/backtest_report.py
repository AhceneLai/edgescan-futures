"""Rapport de backtest (4.5) : tableaux Markdown, graphiques PNG et prédictions en CSV.

Sortie dans reports/backtest/ (ignoré par git) :
    report.md        le rapport lisible, avec des verdicts calculés à partir des chiffres
    equity.png       gains cumulés en R : tout prendre / meilleur quintile / sélection modèle
    calibration.png  probabilité annoncée vs fréquence réelle de l'objectif
    quintiles.png    R réel moyen par quintile d'espérance annoncée
    predictions.csv  chaque trade testé, avec ses probabilités hors échantillon
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on écrit des fichiers
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import backtest as bt  # noqa: E402
from . import portfolio  # noqa: E402
from . import validation as val  # noqa: E402
from .risk import limits  # noqa: E402

# Palette de référence (validée daltonisme) : 3 séries maximum par graphique.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
T_SIGNIFICANT = 2.0


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_equity(pred: pd.DataFrame, cfg: dict, path: Path) -> None:
    top = pred[bt.top_quintile(pred)]
    model_sel = pred[bt.selections(pred, cfg)["sélection modèle"]]
    series = [
        ("Tout prendre", pred, BLUE),
        ("Meilleur quintile (modèle)", top, ORANGE),
        ("Sélection modèle (config)", model_sel, AQUA),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    for label, trades, color in series:
        if trades.empty:
            continue
        equity = bt.daily_r(trades).cumsum()
        ax.plot(equity.index, equity.to_numpy(), color=color, linewidth=2, label=label)
        ax.annotate(
            f"{label} : {equity.iloc[-1]:+.0f} R",
            (equity.index[-1], equity.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    ax.axhline(0, color=MUTED, linewidth=1)
    _style(ax, "Gains cumulés hors échantillon, nets de frais", "R cumulés")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_calibration(pred: pd.DataFrame, path: Path) -> None:
    hit = pred["outcome"] == "target"
    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=150)
    ax.plot([0, 0.5], [0, 0.5], color=MUTED, linewidth=1, linestyle="--", label="Calibration parfaite")
    for label, col, color in (("Modèle", "p_target", BLUE), ("Fréquences par setup", "b_target", ORANGE)):
        table = bt.calibration_table(pred[col], hit)
        table = table[table["n"] >= 30]
        ax.plot(table["annoncé"], table["réel"], color=color, linewidth=2, marker="o", markersize=8, label=label)
    _style(ax, "P(objectif) : annoncée vs réalisée", "fréquence réelle")
    ax.set_xlabel("probabilité annoncée", color=MUTED)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 0.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_quintiles(q: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    x = np.arange(len(q))
    ax.bar(x, q["réel"], color=BLUE, width=0.6)
    for i, v in enumerate(q["réel"]):
        ax.annotate(f"{v:+.3f}", (i, v), xytext=(0, 4 if v >= 0 else -12), textcoords="offset points", ha="center", fontsize=8)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.margins(y=0.15)  # place pour les étiquettes
    ax.set_xticks(x, q.index)
    _style(ax, "R net moyen réel par quintile d'espérance annoncée", "R par trade")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _md(df: pd.DataFrame, digits: int = 3) -> str:
    """Tableau Markdown (index en première colonne)."""

    def cell(v) -> str:
        if isinstance(v, float | np.floating):
            if np.isnan(v):
                return "—"
            if float(v).is_integer() and abs(v) >= 1:  # nombres de trades
                return f"{int(v):,}".replace(",", " ")
            return f"{v:,.{digits}f}".replace(",", " ")
        return str(v)

    header = ["", *map(str, df.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx), *(cell(v) for v in row)]) + " |")
    return "\n".join(lines)


def deflated_table(pred: pd.DataFrame, trials: pd.DataFrame | None) -> pd.DataFrame:
    """Deflated Sharpe de « tout prendre » et du meilleur quintile, contre les essais du journal."""
    dev = val.dev_trials(trials) if trials is not None else pd.DataFrame(columns=val.TRIAL_COLUMNS)
    top = bt.top_quintile(pred)
    rows = {
        "tout prendre": val.deflated_sharpe(pred["net_r"], dev["sr_all"]),
        "meilleur quintile": val.deflated_sharpe(pred.loc[top, "net_r"], dev["sr_top"]),
    }
    return pd.DataFrame(rows).T


def rolls_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Résultats avec et sans les signaux tombés dans une fenêtre de roll probable."""
    roll = val.near_roll(pred)
    top = bt.top_quintile(pred)
    rows = {}
    for name, mask in (("tout prendre", pd.Series(True, index=pred.index)), ("meilleur quintile", top)):
        for part, keep in (("tous", mask), ("hors fenêtres de roll", mask & ~roll), ("fenêtres de roll", mask & roll)):
            s = bt.trade_stats(pred[keep])
            rows[f"{name} — {part}"] = {k: s.get(k, np.nan) for k in ("trades", "espérance (R)", "t-stat", "profit factor")}
    return pd.DataFrame(rows).T


def _verdicts(
    pred: pd.DataFrame,
    cfg: dict,
    robust: dict[str, pd.DataFrame] | None = None,
    deflated: pd.DataFrame | None = None,
    risk_result: dict[str, pd.DataFrame] | None = None,
) -> list[str]:
    scores = bt.brier_scores(pred)
    allstats = bt.trade_stats(pred)
    top = bt.trade_stats(pred[bt.top_quintile(pred)])
    n_sel = int(bt.selections(pred, cfg)["sélection modèle"].sum())
    beats = scores["modèle"] < scores["fréquences par setup"]
    lines = [
        f"- **Le modèle bat-il les fréquences par setup ?** {'Oui' if beats else 'Non'} "
        f"(Brier {scores['modèle']:.4f} vs {scores['fréquences par setup']:.4f} ; plus bas = meilleur).",
        f"- **Tout prendre est-il rentable ?** {'Oui' if allstats['espérance (R)'] > 0 else 'Non'} "
        f"({allstats['espérance (R)']:+.3f} R par trade, t = {allstats['t-stat']:.2f}).",
        f"- **Le meilleur quintile du modèle est-il significativement positif ?** "
        f"{'Oui' if top['t-stat'] >= T_SIGNIFICANT else 'Non'} "
        f"({top['espérance (R)']:+.3f} R par trade, t = {top['t-stat']:.2f} ; il faut t ≥ {T_SIGNIFICANT:g}).",
        f"- **La règle de sélection de config.yaml** retient {n_sel} trades"
        + (" : trop peu pour conclure." if n_sel < 100 else "."),
    ]
    if robust and "dates de réentraînement décalées" in robust:
        t = robust["dates de réentraînement décalées"]["meilleur quintile (t-stat)"]
        stable = (t >= T_SIGNIFICANT).all()
        lines.append(
            f"- **Ce résultat résiste-t-il à un décalage des dates de réentraînement ?** {'Oui' if stable else 'Non'} "
            f"(t entre {t.min():.2f} et {t.max():.2f} selon le décalage)."
        )
    if deflated is not None:
        d = deflated.loc["meilleur quintile"]
        ok = d["DSR"] >= val.DSR_THRESHOLD
        lines.append(
            f"- **Avantage une fois corrigé du nombre d'essais (Deflated Sharpe) ?** {'Oui' if ok else 'Non'} "
            f"(meilleur quintile : DSR = {d['DSR']:.2f} avec {int(d['essais'])} essai(s) au journal ; "
            f"il faut ≥ {val.DSR_THRESHOLD:g})."
        )
    if risk_result is not None and not risk_result["days"].empty and (risk_result["days"]["pris"] > 0).any():
        summary = portfolio.risk_summary(risk_result, cfg)["valeur"]
        ok = summary["journées au-delà de la limite"] == 0
        lines.append(
            f"- **Les limites de risque sont-elles respectées ?** {'Oui' if ok else 'Non'} "
            f"(pire journée : {summary['pire journée (% capital)']:.2f} % du capital ; "
            f"limite {summary['limite de perte du jour (% capital)']:.2f} %)."
        )
        calib = portfolio.mc_calibration(risk_result)
        tail = calib.loc["corrélé — P(perte ≥ VaR 95 %)"]
        indep = calib.loc["indépendant — P(perte ≥ VaR 95 %)"]
        fair = abs(tail["z"]) < portfolio.Z_SIGNIFICANT
        lines.append(
            f"- **Le Monte Carlo annonce-t-il juste les mauvaises journées ?** {'Oui' if fair else 'Non'} "
            f"(pertes ≥ VaR 95 % : {tail['annoncé']:.1%} annoncées, {tail['réalisé']:.1%} réelles, z = {tail['z']:.2f} ; "
            f"sans corrélations : {indep['annoncé']:.1%} annoncées, z = {indep['z']:.2f})."
        )
    return lines


def _risk_section(risk_result: dict[str, pd.DataFrame] | None, cfg: dict) -> list[str]:
    if risk_result is None or risk_result["days"].empty:
        return []
    acc, lim = cfg["account"], limits(cfg)
    equity = f"{acc['equity']:,}".replace(",", " ")
    reasons = portfolio.decision_reasons(risk_result)
    return [
        "",
        "## Risque : taille, limites et Monte Carlo (phase 5)",
        "",
        "Chaque soir, tous les setups sont candidats, classés par espérance du modèle ; les limites choisissent et "
        f"dimensionnent les trades (capital fixe {equity} $, risque {acc['risk_per_trade_pct']} % par trade "
        f"frais compris, {lim['max_trades']} trades max, perte max {acc.get('max_daily_loss_pct', 1.5)} % par jour, "
        f"risque corrélé max {acc.get('max_correlated_risk_pct', 1.0)} %). Les seuils de sélection ne sont pas appliqués "
        "ici : on valide la mécanique du risque, pas l'avantage. Capital fixe : les gains ne sont pas réinvestis.",
        "",
        _md(portfolio.risk_summary(risk_result, cfg), 2),
        "",
        "### Trades réduits ou refusés",
        "",
        _md(reasons) if not reasons.empty else "Aucun.",
        "",
        "### Le Monte Carlo dit-il vrai ?",
        "",
        "Chaque soir, le Monte Carlo annonce une espérance, une probabilité de journée gagnante et une perte à 95 % "
        "(VaR). Si ses annonces sont justes, les fréquences réelles suivent les moyennes annoncées (|z| < 2). "
        "Le Monte Carlo « indépendant » ignore les corrélations entre trades : il doit sous-estimer les mauvaises journées. "
        "L'espérance dépend du modèle de probabilités, pas seulement du Monte Carlo.",
        "",
        _md(portfolio.mc_calibration(risk_result), 3),
    ]


def write_report(
    pred: pd.DataFrame,
    cfg: dict,
    out_dir: str | Path,
    robust: dict[str, pd.DataFrame] | None = None,
    trials: pd.DataFrame | None = None,
    title: str = "Rapport de backtest walk-forward",
    note: str = "",
    risk_result: dict[str, pd.DataFrame] | None = None,
) -> Path:
    """trials : journal des essais (validation.load_trials), pour le Deflated Sharpe. note : paragraphe d'en-tête.

    risk_result : sortie de portfolio.risk_backtest (taille, limites et Monte Carlo rejoués sur l'historique).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    q = bt.quintiles(pred)
    plot_equity(pred, cfg, out / "equity.png")
    plot_calibration(pred, out / "calibration.png")
    plot_quintiles(q, out / "quintiles.png")
    pred.to_csv(out / "predictions.csv", index=False)

    scores = pd.DataFrame({"Brier": bt.brier_scores(pred)})
    deflated = deflated_table(pred, trials)
    first, last = pred["entry_date"].min(), pred["entry_date"].max()
    ambiguous = float(pred["ambiguous"].mean()) if "ambiguous" in pred else np.nan
    parts = [
        f"# {title}",
        "",
        *([note, ""] if note else []),
        f"{len(pred)} trades testés hors échantillon, du {first:%Y-%m-%d} au {last:%Y-%m-%d}, "
        f"{pred['block_start'].nunique()} réentraînements (tous les {cfg['model'].get('retrain_every_days', 63)} "
        "jours de cotation, sur le passé uniquement). Résultats en R, nets de frais.",
        "",
        "## Verdicts",
        "",
        *_verdicts(pred, cfg, robust, deflated, risk_result),
        "",
        "## Qualité des probabilités (4.2)",
        "",
        _md(scores, 4),
        "",
        "![Calibration](calibration.png)",
        "",
        _md(bt.calibration_table(pred["p_target"], pred["outcome"] == "target")),
        "",
        "## Tout prendre vs sélection (4.3)",
        "",
        _md(bt.compare_selections(pred, cfg)),
        "",
        "![Gains cumulés](equity.png)",
        "",
        "### Le modèle classe-t-il les trades ?",
        "",
        "![Quintiles](quintiles.png)",
        "",
        _md(q),
        "",
        "### Par setup",
        "",
        _md(bt.stats_by(pred, "setup")),
        *_risk_section(risk_result, cfg),
        "",
        "## Tests multiples (4.6)",
        "",
        "Chaque configuration backtestée est un essai (journal : `docs/trials.csv`). Le *seuil du hasard* est le "
        "Sharpe par trade que le meilleur de ces essais atteindrait sans aucun avantage ; le DSR est la probabilité "
        f"que le vrai Sharpe le dépasse. Il faut DSR ≥ {val.DSR_THRESHOLD:g}. Limite : les trades d'un même jour "
        "ne sont pas indépendants, ce qui rend le DSR un peu optimiste.",
        "",
        _md(deflated, 3),
        "",
        "## Données : rolls et trades ambigus (4.6)",
        "",
        "Séries continues Yahoo non ajustées : un signal tombé près d'une échéance peut venir du saut de prix au "
        f"changement de contrat. Fenêtre : {val.ROLL_DAYS_BEFORE} jours de cotation avant l'échéance à "
        f"{val.ROLL_DAYS_AFTER} après. Si les deux parties donnent des conclusions différentes, les rolls faussent "
        "le résultat.",
        "",
        _md(rolls_table(pred)),
        "",
        f"Trades ambigus (stop et objectif touchés le même jour, comptés en stop) : {ambiguous:.1%}.",
    ]
    if robust:
        parts += ["", "## Robustesse (4.4)"]
        for name, table in robust.items():
            parts += ["", f"### {name.capitalize()}", "", _md(table)]
    parts += [
        "",
        "---",
        "Limites : barres journalières (si stop et objectif sont touchés le même jour, on compte un stop), "
        "contrats continus Yahoo non ajustés aux rolls, frais fixes. Outil d'aide à la décision, pas un conseil.",
    ]
    path = out / "report.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path
