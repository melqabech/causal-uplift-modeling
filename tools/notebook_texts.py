"""Textes d'interprétation des notebooks (rédigés après exécution du pipeline sur Criteo v2.1)."""

TEXTS = {
"01_intro": """# 01 — Données et validation du protocole expérimental

**Objectif** : vérifier que la comparaison traité / témoin est crédible avant toute estimation (Phase 1 du *Causal Identification & Interpretability Framework*).

- Données : Criteo Uplift v2.1 **corrigée**, 13 979 592 lignes (la v1 de 25,3 M lignes contenait une fuite).
- `treatment` = affectation randomisée → traitement principal (ITT). `exposure` = exposition effective, post-affectation → jamais une variable explicative.
- Partition stratifiée train 50 % / validation 20 % / test 30 %.""",
"01_smd": """## Équilibre des covariables

Seuils indicatifs : |SMD| < 0,1 équilibre satisfaisant ; 0,1–0,2 à examiner ; > 0,2 déséquilibre notable.
Avec 14 M d'observations, les p-valeurs KS sont minuscules même pour des écarts négligeables : on lit les **tailles d'effet** (SMD, statistique KS), pas les p-valeurs.

**Résultat** : max |SMD| = 0,049 (f3), aucune variable au-dessus de 0,05 ; KS maximal 0,014. Rapports de variances jusqu'à 1,32 (f1) : dispersion un peu plus forte chez les traités pour f1, f5, f3.""",
"01_propensity": """## Peut-on prédire l'affectation ?

Une AUC de 0,509 (logistique) / 0,510 (LightGBM) semble « proche de 0,5 », mais elle dépasse nettement le 99ᵉ centile de la distribution sous affectation aléatoire (0,501, obtenue en permutant T).

Le tableau des déciles de e(x) en donne la raison : le dernier décile combine un ratio de traitement plus élevé (86,8 % contre ≈ 85 %) **et** des niveaux de visite / conversion beaucoup plus élevés. Criteo agrège plusieurs tests aux ratios d'affectation différents : chaque test est randomisé, mais la base poolée présente un **biais de composition**. Conséquence : on estime e(x) et on l'utilise dans IPW / AIPW / X / R / DR-Learner.""",
"01_post": """## Menaces post-randomisation

- Non-respect **unilatéral** : 3,6 % des traités exposés, aucun témoin exposé.
- Pas d'attrition (aucune valeur manquante), aucune conversion sans visite.
- Les exposés diffèrent fortement des non-exposés (|SMD| jusqu'à 1,47) : `exposure` n'est pas randomisée et ne peut servir de traitement.""",
"01_conclusion": """## Conclusion de la phase 1

L'équilibre covariable par covariable est satisfaisant, mais le diagnostic P(T | X) révèle une composition non aléatoire de la base poolée. L'identification causale reste valable **conditionnellement à X** ; tous les estimateurs pondérés utilisent la propension estimée. Réserve : la preuve institutionnelle de la randomisation relève de la documentation Criteo ; nos diagnostics sont empiriques.""",
"02_intro": """# 02 — Effet moyen (ITT) : benchmark économétrique

Estimateurs comparés : différence de moyennes (IC de Neyman, test z), logit avec indicatrice de traitement (simple et ajusté) lu sur l'**échelle des probabilités** (différence de risques par g-computation, erreur-type par méthode delta), estimateur de Lin (MCO avec interactions centrées, HC1), IPW Hájek et post-stratification sur e(x).""",
"02_conclusion": """## Lecture

- Conversion : différence brute +0,115 pt (lift +59 %) ; tous les estimateurs ajustés convergent vers **+0,095 à +0,100 pt** (IPW +0,098 [0,091 ; 0,106]), soit ≈ +51 %.
- Visite : différence brute +1,03 pt contre **+0,74 pt** (IPW) à +0,79 pt (Lin).
- L'écart (5 erreurs-types pour la conversion, 20 pour la visite) est la conséquence chiffrée du biais de composition détecté en phase 1.
- L'odds ratio (1,58) n'est pas l'effet : la grandeur décisionnelle est la différence de probabilités.""",
"03_intro": """# 03 — Modèles d'effets hétérogènes (CATE)

Huit estimateurs : logit avec interactions T×X (benchmark économétrique), S-Learner, T-Learner (logistique L2 et LightGBM), X-Learner, R-Learner, DR-Learner, Causal Forest (EconML).

- Optuna (15 essais) sur les nuisances (log-loss de validation) et sur l'étape finale du DR-Learner (perte DR de validation).
- Cross-fitting (2 plis) pour μ₀, μ₁, m et e(x) dans R / DR.
- Pénalité de la logistique choisie sur la validation. Le test n'intervient dans aucun choix.""",
"03_logit": """## Logit avec interactions

Le test de Wald joint H₀ : δ = 0 (12 interactions) rejette l'absence d'hétérogénéité linéaire sur l'échelle logit (χ²(12) = 57,7, p = 6·10⁻⁸). Ce modèle sert de référence : le Machine Learning révèle-t-il une hétérogénéité supplémentaire, et améliore-t-elle le ciblage ? (réponse au notebook 04 : oui, mais modestement).""",
"03_distrib": """## Distribution des CATE prédits

Tous les modèles prédisent une distribution très asymétrique : médiane quasi nulle, 90ᵉ centile ≈ ATE, 99ᵉ centile 15 à 25 fois l'ATE. Les R- et DR-Learners prédisent une valeur plancher commune pour plus de la moitié des individus (d'où le départage aléatoire des ex aequo dans toutes les métriques de classement). Le T-Learner LightGBM produit 17 % de CATE négatifs, artefact de deux modèles ajustés séparément.""",
"04_intro": """# 04 — Évaluation, validation de l'hétérogénéité et interprétabilité

Conventions : individus triés par CATE prédit décroissant (ex aequo départagés au hasard). Qini Q(φ) = Y_T(φ) − Y_C(φ)·N_T(φ)/N_C(φ), courbes pondérées par 1/e(x). Qini normalisé = moyenne de [Q(φ) − φ·Q(1)] / Q(1) (0 = aléatoire). IC : 200 bootstraps à poids de Poisson appariés entre modèles. Le modèle retenu est choisi sur la **validation**.

**Résultat** : S-Learner retenu (Qini normalisé validation 0,455, test 0,456 [0,444 ; 0,469]) ; à égalité statistique avec X- et R-Learner ; tous les modèles battent très largement le hasard (uplift dans le top 10 % ≈ 8,6 × l'ATE).""",
"04_gate": """## GATE par décile, calibration (BLP) et RATE

Le GATE de chaque décile est la moyenne du score AIPW (doublement robuste, e(x) estimé). Le décile D10 du S-Learner a un effet de **+0,87 pt** [0,76 ; 0,99] contre ≈ 0 pour D1–D7 : **88 % de l'effet total** est porté par 10 % de la population. Prédit et observé coïncident (D10 : 0,874 vs 0,872).

BLP : régression du score AIPW sur le CATE prédit centré. Pente > 0 pour les 8 modèles (p < 10⁻⁹ après Holm) ; pente ≈ 1 (bien calibré) pour X, R, DR, S et Causal Forest ; < 1 (sur-dispersion) pour le logit et les T-Learners. Aucun décile à effet significativement négatif : pas de *sleeping dogs* détectés.""",
"04_interp": """## Interprétabilité

SHAP du modèle final du DR-Learner : f4, f3, f10, f9, f11 dominent. L'importance de la Causal Forest met en avant f8, f9, f3, f10 : les variables anonymisées sont corrélées et se substituent, on retient le groupe {f3, f4, f8, f9, f10}.

Arbre de synthèse (ajusté sur la validation, effets mesurés sur le test) : **f4 > 10,655** isole 4,3 % de la population avec un effet de **+1,63 pt**, 16 fois l'ATE ; le segment majoritaire (71 %) n'a quasiment aucun effet (+0,008 pt).

Ces outils expliquent les **prédictions** du modèle de CATE, pas un mécanisme causal ; aucune signification métier ne peut être donnée à f0–f11.""",
"04_stab": """## Stabilité

Trois ré-entraînements sur 50 % du train avec des graines différentes : le DR-Learner est très stable (Qini 0,426 ± 0,003, Spearman moyen 0,87, Jaccard du top 10 % 0,77), le T-Learner beaucoup moins (0,373 ± 0,018 ; 0,60 ; 0,66). Le D10 du modèle retenu se retrouve dans deux moitiés indépendantes du test (0,83 et 0,91 pt).
Note : le taux de « même décile » du DR-Learner est flatté par sa valeur plancher commune (départage aléatoire identique entre runs) ; le Jaccard du top 10 % est l'indicateur à retenir.""",
"05_intro": """# 05 — Politique de ciblage, variables instrumentales, résultat visite et robustesse

Valeur hors échantillon (test) de Treat None / Treat All / ciblage du top k % selon (a) l'uplift prédit, (b) la probabilité de conversion si traité (modèle de réponse), (c) un ordre aléatoire. Estimateurs IPW et doublement robuste (e(x) estimé), IC bootstrap.

**Résultat** : traiter 5 % de la population (S-Learner) capte 80 % des conversions incrémentales de « tout traiter » (791 vs 994 pour 1 M), 20 % en capte 95 %.""",
"05_iv": """## Extension VI : effet de l'exposition réelle

`treatment` instrumente `exposure`. Pertinence : F ≈ 443 000. Monotonicité automatique (aucun témoin exposé). Exclusion : plausible, non testable. Avec non-respect unilatéral, le LATE est l'effet sur les exposés (Bloom).

Conversion : LATE **+2,79 pts** [2,59 ; 3,00] contre +5,25 pts en comparaison naïve exposés / non exposés (surestimation de 88 %). Visite : +21,0 pts contre +37,9.""",
"05_visit": """## Résultat secondaire : la visite

X-Learner retenu sur la validation (Qini 0,439) ; sur le test, X, R, DR, S et Causal Forest sont à égalité (0,43–0,44) et battent le logit et les T-Learners. L'hétérogénéité est moins concentrée que pour la conversion (GATE croissant régulièrement, D10 = +5,9 pts). Contrairement à la conversion, **l'uplift bat le modèle de réponse** pour cibler 5 à 10 % de la population (+1 486 visites incrémentales pour 1 M à 5 %) : les gros visiteurs habituels sont en partie des *sure things*.""",
"05_robust": """## Robustesse

L'AIPW avec e(x) estimé et avec e constant donnent des ATE très proches (conversion 0,099 vs 0,100 pt ; visite 0,738 vs 0,730 pt), et tous deux s'écartent de la différence brute : c'est l'ajustement sur X qui corrige le biais de composition. Les conclusions (ordre des modèles, concentration de l'effet) ne dépendent ni du learner, ni de la pondération des courbes, ni du sous-échantillon d'entraînement.""",
"05_conclusion": """## Conclusion

1. Effet moyen modeste (+0,10 pt de conversion, ≈ +51 %), mais extrêmement concentré : 10 % des individus portent ≈ 88 % de l'effet.
2. La validation du protocole a révélé un biais de composition qui gonfle l'estimation naïve de 17 % (conversion) à 40 % (visite).
3. S, X, R, DR-Learner et Causal Forest classent aussi bien ; R / DR sont les mieux calibrés et les plus stables.
4. Cibler 5 % capte 80 % des conversions incrémentales ; pour la conversion, un modèle de réponse ferait presque aussi bien, pas pour la visite.
5. L'effet de l'exposition réelle (LATE +2,8 pts) est presque deux fois plus faible que ce que suggère la comparaison naïve exposés / non exposés.""",
}
