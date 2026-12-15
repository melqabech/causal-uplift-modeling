# Causal Uplift Modeling — effets hétérogènes et optimisation du ciblage (Criteo v2.1)

Projet de portfolio Data Science (spécialisation banque de détail / marketing digital). Un travail de **Causal Machine Learning à dimension économétrique**, pas une simple comparaison d'algorithmes. Trois questions :

1. Quel est l'effet causal moyen (ITT) d'une campagne publicitaire ?
2. Cet effet varie-t-il selon les caractéristiques des individus (CATE) ?
3. Exploiter cette hétérogénéité améliore-t-il une politique de ciblage, hors échantillon ?

## Données
[Criteo Uplift Prediction Dataset](https://ailab.criteo.com/criteo-uplift-prediction-dataset/), **version corrigée v2.1 : 13 979 592 lignes** (la v1 de 25,3 M lignes contenait une fuite, cf. erratum Criteo). 12 variables anonymisées f0–f11, `treatment` (affectation, 85 %), `exposure` (exposition effective), `visit` (4,7 %), `conversion` (0,29 %). Licence **CC BY-NC-SA 4.0** : données brutes non redistribuées, placer `criteo-research-uplift-v2.1.csv.gz` dans `data/raw/`.

## Protocole (Causal Identification & Interpretability Framework)
- **Phase 1 — Plan expérimental** : SMD / love plot, distributions et KS, rapport de variances, P(T | X) comparé à une distribution de permutation, menaces post-randomisation.
- **Phase 2 — Identification** : ITT sur `treatment` (jamais `exposure`) : différence de moyennes, logit simple / ajusté lu en différence de risques, estimateur de Lin, IPW et post-stratification sur e(x).
- **Phase 3 — CATE** : logit avec interactions T×X, S-, T- (logistique L2 / LightGBM), X-, R-, DR-Learner, Causal Forest (EconML). Optuna sur les nuisances et l'étape finale DR, cross-fitting.
- **Phase 4 — Validation de l'hétérogénéité** : Qini / AUUC / uplift@k (bootstrap apparié), GATE par décile (score AIPW), BLP (calibration + test d'hétérogénéité), RATE / TOC, correction de Holm, SHAP, arbre de synthèse, dépendance partielle, stabilité.
- **Phase 5 — Politique** : Treat None / Treat All / top k % (uplift, réponse, aléatoire), valeurs IPW et doublement robustes, scénarios de coûts **hypothétiques** ; extension **VI** (effet de l'exposition, LATE).
- Partition stratifiée train 50 % / validation 20 % / test 30 % ; **tous les choix sur la validation**, le test ne sert qu'à l'évaluation finale.

## Résultats principaux (test, 4,19 M lignes)

**1. La base n'est pas parfaitement randomisée une fois poolée.** Covariables équilibrées (max |SMD| = 0,049) mais P(T | X) a une AUC de 0,510, au-delà du 99ᵉ centile sous permutation (0,501) : Criteo agrège plusieurs tests aux ratios d'affectation différents, et le sous-ensemble le plus traité (86,8 %) est aussi celui qui convertit le plus. La différence de moyennes brute **surestime l'effet de 17 % (conversion) et 40 % (visite)** ; tous les estimateurs ajustés convergent.

| ITT | Différence brute | **IPW e(x) estimé** | Lin | AIPW (test) |
|---|---|---|---|---|
| Conversion | +0,115 pt | **+0,098 pt** [0,091 ; 0,106] (≈ +51 %) | +0,100 pt | +0,099 pt |
| Visite | +1,034 pt | **+0,740 pt** [0,710 ; 0,771] | +0,788 pt | +0,738 pt |

**2. L'effet est extrêmement concentré.**

| Modèle (conversion) | Qini normalisé test [IC 95 %] | Uplift@10 % | Pente BLP |
|---|---|---|---|
| Logit interactions | 0,416 [0,396 ; 0,435] | 0,83 pt | 0,62 |
| **S-Learner LightGBM (retenu sur la validation)** | **0,456 [0,444 ; 0,469]** | 0,86 pt | 0,89 |
| T-Learner logistique / LightGBM | 0,439 / 0,384 | 0,85 / 0,80 pt | 0,75 / 0,50 |
| X-Learner | 0,440 [0,413 ; 0,467] | 0,85 pt | 0,92 |
| R-Learner / DR-Learner | 0,440 / 0,435 | 0,84 / 0,85 pt | 0,98 / 0,96 |
| Causal Forest | 0,437 [0,420 ; 0,452] | 0,82 pt | 1,13 |

- GATE du décile D10 : **+0,87 pt** [0,76 ; 0,99] contre ≈ 0 pour D1–D7 : **10 % des individus portent 88 % de l'effet**. Prédit et observé coïncident (0,874 vs 0,872).
- Hétérogénéité significative pour les 8 modèles (BLP, p < 10⁻⁹ après Holm) ; aucun groupe à effet négatif (*sleeping dogs*) détecté.
- Règle de synthèse : **f4 > 10,655** isole 4,3 % de la population avec un effet de **+1,63 pt (16 × l'ATE)** ; 71 % de la population n'a quasiment aucun effet.
- Stabilité : DR-Learner Qini 0,426 ± 0,003 sur 3 ré-entraînements (Jaccard du top 10 % : 0,77) ; T-Learner beaucoup plus instable.

**3. Le ciblage capte l'essentiel de l'effet avec une fraction du budget.** Pour 1 M d'utilisateurs : Treat All = 994 conversions incrémentales ; top 5 % (S-Learner) = **791 (80 %)**, top 20 % = 945 (95 %). Résultat honnête : pour la conversion, un **modèle de réponse** cible aussi bien (Spearman 0,99 avec l'uplift : l'effet est proportionnel à la conversion de base). Pour la **visite**, l'uplift bat le modèle de réponse (+1 486 visites incrémentales pour 1 M à 5 % ciblés, IC [1 232 ; 1 739]).

**4. Effet de l'exposition réelle (VI).** `treatment` instrumente `exposure` (non-respect unilatéral, F ≈ 443 000) : LATE = **+2,8 pts** de conversion chez les exposés, contre +5,2 pts en comparaison naïve exposés / non exposés (surestimation de 88 %).

Rapport complet : [`reports/rapport_causal_uplift.md`](reports/rapport_causal_uplift.md) · Cahier des charges : [`reports/cahier_des_charges.md`](reports/cahier_des_charges.md)

## Limites
Variables anonymisées (aucune interprétation métier), publicité numérique et non produits bancaires, CATE ≠ effet individuel, conversions rares, agrégation de tests sans identifiant (ajustement par e(x)), SUTVA non testable, pas de ROI réel (scénarios de coûts hypothétiques).

## Structure
```
run_pipeline.py           pipeline complet (étapes reprenables : --stages)
src/                      config, data, validation, ate, learners, evaluation, interpret, policy, iv, plots
notebooks/                01 validation → 02 ITT → 03 CATE → 04 évaluation / interprétabilité → 05 politique / VI / visite
reports/                  rapport, cahier des charges, results.json, figures/, tables/
dashboard/app.py          Streamlit (validation, modèles, GATE, politiques avec curseurs coût / valeur, VI)
tests/                    tests sur données synthétiques à effets connus
tools/                    génération des notebooks
models/                   propension e(x) + S, T-logistique, R, DR-Learners (les autres modèles sont régénérés par le pipeline)
```

## Reproduire
```bash
pip install -r requirements.txt
python run_pipeline.py                        # ≈ 3 h sur 4 CPU / 15 Go
python run_pipeline.py --synthetic --fast     # test du code en 5 min sur données simulées
pytest -q
python tools/build_notebooks.py && jupyter nbconvert --execute --inplace notebooks/*.ipynb
streamlit run dashboard/app.py
```

Source : Diemert, Betlei, Renaudin, Amini (2018). *A Large Scale Benchmark for Uplift Modeling*. Criteo AI Lab — CC BY-NC-SA 4.0.
