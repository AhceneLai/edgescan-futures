---
name: quant-standards
description: Standards d'un desk quant institutionnel pour EdgeScan. À appliquer AVANT d'écrire ou de modifier du code de features, setups, labels, modèle, backtest, risque ou rapport, et avant d'annoncer un résultat de backtest. Couvre fuite du futur, tests multiples (Deflated Sharpe), validation purgée, rolls, coûts, échantillon réservé, reproductibilité et revue de code.
---

# Standards quant — EdgeScan

Objectif : du code qu'un quant senior d'une institution validerait. **Le but n'est pas de trouver un avantage, c'est de ne
jamais s'en inventer un.** Un résultat négatif bien établi vaut mieux qu'un résultat positif fragile.

Réponds à l'utilisateur en français. Il fait ses commits lui-même : ne jamais lancer `git commit` ni `git push`.

## 1. Avant de coder : la checklist

Pour chaque changement touchant `features.py`, `setups.py`, `dataset.py`, `model.py`, `backtest.py`, `risk.py` :

1. **Information disponible à la date de décision ?** Le signal est décidé à la clôture J, l'entrée se fait à l'ouverture J+1.
   Toute valeur utilisée doit être calculable avec les barres ≤ J. Niveaux, canaux, moyennes : `.shift(1)` quand la barre J
   elle-même ne doit pas compter (Donchian).
2. **Test de non-look-ahead** : toute nouvelle feature est ajoutée au test qui perturbe le futur et vérifie que le passé
   ne bouge pas (`tests/test_features.py`). Pas de feature sans ce test.
3. **Entraînement sur le passé seulement** : un trade n'entre dans l'entraînement que si son issue est connue
   (`exit_date < block_start`), pas seulement son signal. Les normalisations, calibrateurs, tables (`close_r_table`) sont
   appris dans le bloc d'entraînement, jamais sur tout l'historique.
4. **Purge et embargo** : si l'horizon d'un label dépasse 1 jour, retirer de l'entraînement les trades dont la fenêtre
   chevauche le bloc de test, et ajouter un embargo d'au moins l'horizon du label.
5. **Coûts** : commission + slippage aller-retour, en R. Toute stratégie annoncée doit aussi être montrée avec frais
   doublés. Si elle ne survit pas aux frais doublés, le dire.
6. **Reproductibilité** : seeds fixés, grille de réentraînement ancrée au calendrier (`block_starts`), aucune dépendance à
   l'heure d'exécution ou à l'ordre des dictionnaires. Deux exécutions sur les mêmes données = mêmes chiffres.

## 2. Tests multiples : compter chaque essai

Chaque variante essayée (nouveau setup, autre stop/objectif, autre seuil, autre feature, autre modèle) est un **essai**.
Le meilleur de N essais est biaisé vers le haut, même sans aucun avantage réel.

- **Journal des essais** : `edgescan backtest` inscrit automatiquement chaque configuration dans `docs/trials.csv`
  (empreinte de la config, Sharpe par trade, t-stat, trades ; variantes ±20 % comprises). N = lignes `dev` + `robustesse`.
  Un backtest lancé autrement (notebook, script) doit y être ajouté avec `validation.record_trial`.
- **Deflated Sharpe Ratio** (Bailey & López de Prado, 2014), implémenté dans `validation.deflated_sharpe` et
  affiché dans le rapport :

  ```
  SR̂     = Sharpe par trade (non annualisé), T = nombre de trades
  V      = variance des SR̂ des N essais
  SR₀    = √V · [(1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))],   γ = 0,5772 (Euler–Mascheroni)
  DSR    = Φ( (SR̂ − SR₀)·√(T−1) / √(1 − skew·SR̂ + (kurt − 1)/4 · SR̂²) )
  ```
  `kurt` est la kurtosis brute (3 pour une loi normale), pas l'excès. DSR ≥ 0,95 pour parler d'avantage.
- Sans DSR, exiger au minimum t ≥ 3 (et non 2) dès que plus de quelques essais ont été faits.
- **Ne jamais ajuster une règle après avoir vu le backtest pour améliorer le chiffre** sans le compter comme un essai et
  le dire à l'utilisateur.

## 3. Échantillon réservé

Les trades entrés depuis `validation.holdout_start` (2025-01-01) sont **réservés** : `edgescan backtest` s'arrête avant,
aucun réglage ni sélection de setup ne les regarde. `edgescan backtest --final` les ouvre une seule fois (refusé ensuite,
l'ouverture est inscrite au journal). Si le résultat y est mauvais, on ne retouche pas et on ne relance pas : la
stratégie est rejetée. 2025-2026 a déjà été vu à la phase 4 : pour les 4 setups actuels, ce n'est pas un test vierge.

## 4. Données

- **Rolls** : les séries continues Yahoo (`ES=F`, …) ne sont pas ajustées. Les sauts de roll faussent ATR, gaps, niveaux et
  signaux. En attendant des données par échéance (1.3), le rapport compare les résultats avec et sans les signaux tombés
  dans une fenêtre de roll (`validation.near_roll`, calendrier d'échéances CME). Toute conclusion doit tenir hors fenêtres.
- **Ordre intrajournalier inconnu** : stop et objectif touchés le même jour = stop (conservateur), avec le drapeau
  `ambiguous`. Rapporter la part de trades ambigus avec chaque résultat.
- Jours fériés et séances courtes via `sessions.py`, jamais en dur.
- Toute nouvelle source passe par `quality.check_bars` avant d'être utilisée.

## 5. Statistiques à rapporter

Pour tout résultat présenté : nombre de trades, espérance en R avec t-stat, profit factor, drawdown max, résultat avec
frais doublés, résultat par année et par contrat, comparaison à la baseline naïve (fréquences par setup), et la stabilité
selon le décalage de la grille de réentraînement. Sous 20 trades : pas de Sharpe ni de t-stat (`MIN_TRADES_FOR_STATS`).

**Un modèle qui ne bat pas la baseline en Brier n'apporte rien**, même si son meilleur quintile semble positif.

## 6. Qualité du code

- Fonctions pures pour les calculs (pas d'E/S, pas d'état global), E/S dans `cli.py` / `storage.py` / `backtest_report.py`.
- Type hints sur les signatures publiques ; docstring qui dit les unités (points, ATR, R, $) et la convention de date.
- Chaque métrique a un test avec une valeur calculée à la main (`tests/test_backtest.py` en est le modèle).
- Pas de `except` silencieux. Une donnée manquante est NaN, jamais 0 par défaut sauf justification écrite.
- Vectoriser avec pandas/numpy ; pas de boucle Python sur les barres sauf pour la logique séquentielle des labels.
- Avant de rendre : `make lint` et `make test` passent. Annoncer le nombre de tests.

## 7. Communication des résultats

Dire d'abord le verdict (avantage prouvé ou non), puis les chiffres. Ne jamais présenter un quintile, un setup ou une année
favorable isolés comme un avantage. Rappeler les limites (rolls, barres journalières, nombre d'essais). Outil d'aide à la
décision, pas un conseil en investissement.

## Chantiers ouverts (à jour au 2026-12-10)

- Séries continues non ajustées aux rolls (`data.py`) : il faut des données par échéance (tâche 1.3).
- Purge et embargo : inutiles tant que l'horizon des labels est d'une séance ; à ajouter si l'horizon s'allonge.
- Résultat de la phase 4 : aucun avantage prouvé ; `bollinger_reversion` significativement négatif (t = −4,3).
