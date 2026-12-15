# Causal Uplift Modeling — estimation des effets hétérogènes et optimisation du ciblage

*Criteo Uplift Prediction Dataset v2.1 (version corrigée, 13 979 592 observations). Toutes les métriques de performance sont calculées sur un échantillon de test de 4,19 M lignes jamais utilisé pour un choix de modèle.*

---

## Résumé exécutif

| Question | Réponse | Preuve principale |
|---|---|---|
| Quel est l'effet moyen de l'affectation à la campagne ? | **+0,098 point de conversion** (IC 95 % [0,091 ; 0,106]), soit **+51 %** par rapport au témoin ; **+0,74 point de visite** | IPW Hájek sur 13,98 M lignes, confirmé par Lin, post-stratification, AIPW |
| La différence de moyennes brute est-elle fiable ? | **Non** : elle surestime l'effet de 17 % (conversion) et de 40 % (visite) | La base agrège plusieurs tests aux ratios d'affectation différents ; e(x) varie de 0,84 à 0,90 |
| L'effet est-il hétérogène ? | **Oui, très fortement** : 10 % des individus portent **≈ 88 % de l'effet** | GATE D10 = +0,87 pt contre ≈ 0 pour D1–D7 ; pente BLP > 0 pour les 8 modèles (p < 10⁻⁹ après Holm) |
| Quel modèle ? | **S-Learner LightGBM** (retenu sur la validation), à égalité statistique avec X- et R-Learner | Qini normalisé test 0,456 [0,444 ; 0,469] |
| Gain de ciblage ? | Traiter **5 %** de la population capte **80 %** des conversions incrémentales de « tout traiter », 20 % en capte 95 % | Valeur de politique doublement robuste, IC bootstrap |
| Effet de l'exposition réelle ? | **+2,8 points** de conversion chez les compliers (LATE), contre +5,2 points en comparaison naïve exposés / non exposés | VI : treatment instrumente exposure (F ≈ 443 000) |

**Résultat le plus honnête du projet** : sur ces données, un modèle de *réponse* (probabilité de conversion si traité) cible presque aussi bien qu'un modèle d'uplift, car l'effet est concentré là où la conversion de base est déjà élevée. La valeur ajoutée de l'uplift est de vérifier cela causalement, pas de l'affirmer (chapitre 7).

---

## Chapitre 1 — Introduction et problématique

Le ciblage marketing classique classe les individus selon leur probabilité de convertir. Or une campagne ne crée de la valeur que chez les individus dont le comportement **change** à cause d'elle :

| Groupe | Sans publicité | Avec publicité | Effet |
|---|---|---|---|
| Persuadables | ne convertissent pas | convertissent | positif |
| Sure things | convertissent | convertissent | nul |
| Lost causes | ne convertissent pas | ne convertissent pas | nul |
| Sleeping dogs | convertissent | ne convertissent pas | négatif |

**Question de recherche** : dans quelle mesure les caractéristiques individuelles permettent-elles de prédire l'hétérogénéité de l'effet causal d'une campagne, et dans quelle mesure l'exploitation de cette hétérogénéité améliore-t-elle une politique de ciblage ?

## Chapitre 2 — Fondements théoriques

Pour chaque individu *i* : résultats potentiels Y_i(1) (affecté au traitement) et Y_i(0). L'effet individuel Y_i(1) − Y_i(0) n'est jamais observé (problème fondamental de l'inférence causale). On estime :

- **ATE** = E[Y(1) − Y(0)] ; **ATT** = E[Y(1) − Y(0) | T = 1] ; sous randomisation ATE = ATT.
- **ITT** : effet de l'*affectation* (`treatment`), et non de l'exposition effective (`exposure`). `exposure` intervient après l'affectation et dépend de l'enchère publicitaire : ce n'est pas une variable randomisée.
- **CATE** τ(x) = E[Y(1) − Y(0) | X = x] : effet moyen d'individus de caractéristiques x. Ce n'est pas l'effet individuel ; il se valide uniquement **par groupes** (GATE, calibration).

Hypothèses d'identification : (i) indépendance (Y(1), Y(0)) ⊥ T | X, garantie *dans chaque test* par la randomisation ; (ii) recouvrement 0 < e(x) < 1 (observé : e(x) ∈ [0,84 ; 0,90]) ; (iii) SUTVA (pas d'interférence, discuté au chapitre 8).

## Chapitre 3 — Données et validation du protocole expérimental

### 3.1 Données

| Élément | Valeur |
|---|---|
| Lignes | 13 979 592 (= version corrigée v2.1 ; la v1 de 25,3 M lignes contenait une fuite) |
| Part traitée | 85,0 % (11 882 655 traités, 2 096 937 témoins) |
| Conversion / visite | 0,292 % / 4,70 % |
| Exposition | 3,60 % des traités, **0 témoin exposé** (non-respect unilatéral) |
| Valeurs manquantes | 0 |
| Conversions sans visite | 0 (cohérence des résultats) |
| Lignes strictement dupliquées | 754 418 (5,4 %) : conservées, cohérent avec des variables discrétisées / hachées |

Partition stratifiée sur (T, conversion, visite) : train 50 % (6,99 M), validation 20 % (2,80 M), test 30 % (4,19 M). Ratio de traitement, taux de conversion et de visite identiques à 10⁻⁶ près dans les trois blocs.

### 3.2 Équilibre des covariables

| Diagnostic | Résultat | Lecture |
|---|---|---|
| max \|SMD\| (12 variables) | **0,049** (f3) ; 0 variable > 0,05 | équilibre satisfaisant (seuil 0,1) |
| KS maximal | 0,014 | distributions quasi superposées ; p-valeurs minuscules uniquement à cause de n = 14 M |
| Rapport de variances | 0,99 à 1,32 (f1 1,32 ; f5 1,22 ; f3 1,19) | dispersion un peu plus forte chez les traités pour 3 variables |

On privilégie les SMD aux tests t : avec 14 M d'observations, toute différence infime est « significative ».

### 3.3 Prédictibilité de l'affectation — le diagnostic décisif

| Modèle P(T = 1 \| X) | AUC hors échantillon |
|---|---|
| Logistique | 0,509 |
| LightGBM | 0,510 |
| Référence sous H₀ (T permuté, 20 tirages) | moyenne 0,500, **99ᵉ centile 0,501** |

L'AUC est proche de 0,5 mais **significativement supérieure** à ce que donnerait une affectation purement aléatoire. La raison apparaît dans les déciles de propension estimée (figure 03b) : le dernier décile a un ratio de traitement de **86,8 %** (contre 84,6–85,0 % ailleurs) **et** des niveaux de résultats très supérieurs (visite 22 %, conversion 1,6 %, contre 0,6 à 6 % et 0,03 à 0,5 % ailleurs).

**Interprétation** : Criteo agrège plusieurs tests d'incrémentalité dont les ratios traité / témoin diffèrent légèrement et dont les populations diffèrent. Chaque test est randomisé, mais la base **poolée** ne l'est pas parfaitement : la sur-représentation des traités dans le sous-ensemble à forte conversion crée un biais de composition (paradoxe de Simpson). L'identification reste valable **conditionnellement à X** (qui permet partiellement de reconnaître le test d'origine), d'où l'usage systématique d'une propension estimée e(x) dans tous les estimateurs pondérés et doublement robustes.

Réserve : ce diagnostic est empirique. La base publiée ne contient pas l'identifiant du test d'origine ; la preuve institutionnelle de la randomisation relève de la documentation Criteo, pas de nos données.

### 3.4 Menaces post-randomisation

| Menace | Vérification | Résultat |
|---|---|---|
| Non-respect | exposure vs treatment | 3,6 % des traités exposés, 0 témoin exposé : non-respect **unilatéral** |
| Attrition | valeurs manquantes par groupe | aucune |
| Cohérence des résultats | conversion sans visite | aucune |
| Sélection à l'exposition | SMD exposés vs non exposés (traités) | jusqu'à **1,47** (f3) : l'exposition n'est **pas** aléatoire |
| Spillovers | non testable avec ces données | discuté en limite |

La dernière ligne justifie de ne jamais utiliser `exposure` comme traitement : les exposés convertissent à 5,4 % contre 0,12 % pour les non-exposés, mais ce sont des populations très différentes.

## Chapitre 4 — Effet moyen (ITT) : benchmark économétrique

| Estimateur | n | Conversion (pt) | IC 95 % | Visite (pt) | IC 95 % |
|---|---|---|---|---|---|
| Différence de moyennes brute | 13,98 M | 0,115 | [0,108 ; 0,122] | 1,034 | [1,006 ; 1,063] |
| Logit T seul → différence de risques | 3 M | 0,111 | [0,097 ; 0,126] | 1,054 | [0,992 ; 1,115] |
| Logit T + X → différence de risques moyenne | 3 M | 0,095 | [0,081 ; 0,109] | 0,671 | [0,617 ; 0,724] |
| Lin : MCO T + X + T×X centrés, HC1 | 3 M | 0,100 | [0,086 ; 0,114] | 0,788 | [0,732 ; 0,843] |
| **IPW Hájek, e(x) estimé (cross-fitting)** | 13,98 M | **0,098** | **[0,091 ; 0,106]** | **0,740** | **[0,710 ; 0,771]** |
| Post-stratification sur 20 quantiles de e(x) | 13,98 M | 0,098 | [0,091 ; 0,105] | 0,778 | [0,749 ; 0,806] |
| AIPW (test, nuisances LightGBM) | 4,19 M | 0,099 | [0,087 ; 0,112] | 0,738 | [0,692 ; 0,784] |

Lecture :
- Taux de conversion traité 0,309 % contre 0,194 % témoin : **lift relatif brut +59 %**, ramené à environ **+51 %** après ajustement.
- Tous les estimateurs qui tiennent compte de X ou de e(x) convergent (0,095 à 0,100 pt) et s'écartent de la différence brute d'environ 5 erreurs-types ; pour la visite l'écart atteint 20 erreurs-types. C'est la traduction chiffrée du biais de composition du §3.3.
- Le coefficient logit (odds ratio 1,58) n'est pas l'effet : l'effet se lit sur l'échelle des probabilités (différence de risques par g-computation, erreur-type par méthode delta).
- **Estimation retenue** : IPW / Lin, soit ≈ **+0,10 point** de conversion. L'ATE, l'ATT et l'ITT coïncident sous randomisation conditionnelle ; la différence brute est présentée comme estimation naïve.

## Chapitre 5 — Méthodologie de Causal Machine Learning

| Modèle | Principe | Base | Détails |
|---|---|---|---|
| Logit avec interactions | logit P(Y) = α + βT + γ'X + δ'(T·X) | statsmodels, 3 M lignes | inférence sur δ |
| S-Learner | un modèle f(X, T), τ = f(x,1) − f(x,0) | LightGBM | |
| T-Learner | μ₀ sur témoins, μ₁ sur traités | Logistique L2 (C choisi en validation) / LightGBM | |
| X-Learner | effets imputés D₁ = Y − μ₀(X), D₀ = μ₁(X) − Y, pondérés par e(x) | LightGBM | |
| R-Learner | perte de Robinson, résidus Y − m(X) et T − e(X) | LightGBM | nuisances cross-fittées (2 plis) |
| DR-Learner | régression du pseudo-résultat AIPW | LightGBM | idem |
| Causal Forest | forêt honnête orthogonalisée (EconML CausalForestDML) | 600 000 lignes | e(x) estimé |

Protocole d'optimisation (conforme à « other notes ») :
- **Optuna** (15 essais, TPE) sur les modèles de nuisance : log-loss de validation. Meilleur : 9 feuilles, 1 003 obs. minimum, learning rate 0,030, λ = 97 — un modèle **fortement régularisé**, logique avec 0,3 % de conversions.
- **Optuna** sur l'étape finale DR : perte DR (MSE du pseudo-résultat) en validation → 5 feuilles, 3 709 obs. minimum, λ = 138.
- Logistique : C = 0,01 retenu sur la validation (pénalisation forte).
- Arrêt précoce sur la validation ; **le choix du modèle retenu se fait sur le Qini de validation**, jamais sur le test.

Temps d'entraînement sur 7 M lignes (4 CPU) : 6 s (T-logistique) à 7 min (X-Learner) ; cross-fitting des nuisances 7 min.

## Chapitre 6 — Résultats et comparaison des modèles

### 6.1 Conventions des métriques

Individus triés par CATE prédit décroissant (ex aequo départagés au hasard : plusieurs learners prédisent une valeur plancher commune et le fichier Criteo n'est pas mélangé). Q(φ) = Y_T(φ) − Y_C(φ)·N_T(φ)/N_C(φ). **Qini normalisé** = moyenne sur φ de [Q(φ) − φ·Q(1)] / Q(1) : 0 = aléatoire. Les courbes sont pondérées par 1/e(x) (traités) et 1/(1 − e(x)) (témoins). Les scores scikit-uplift sont reportés en contrôle croisé. IC : bootstrap à poids de Poisson, 200 tirages, **appariés** entre modèles.

### 6.2 Tableau comparatif (test, conversion)

| Modèle | Qini norm. (valid) | **Qini norm. (test)** | IC 95 % | Uplift@10 % | Pente BLP (SE) | sklift Qini AUC |
|---|---|---|---|---|---|---|
| Logit interactions | 0,422 | 0,416 | [0,396 ; 0,435] | 0,83 pt | 0,62 (0,08) | 0,172 |
| **S-Learner LGBM (retenu)** | **0,455** | **0,456** | **[0,444 ; 0,469]** | 0,86 pt | 0,89 (0,09) | 0,187 |
| T-Learner Logistique | 0,445 | 0,439 | [0,423 ; 0,456] | 0,85 pt | 0,75 (0,09) | 0,182 |
| T-Learner LGBM | 0,352 | 0,384 | [0,337 ; 0,439] | 0,80 pt | 0,50 (0,08) | 0,158 |
| X-Learner LGBM | 0,415 | 0,440 | [0,413 ; 0,467] | 0,85 pt | 0,92 (0,09) | 0,184 |
| R-Learner LGBM | 0,428 | 0,440 | [0,420 ; 0,459] | 0,84 pt | 0,98 (0,12) | 0,178 |
| DR-Learner LGBM | 0,431 | 0,435 | [0,413 ; 0,456] | 0,85 pt | 0,96 (0,12) | 0,176 |
| Causal Forest | 0,438 | 0,437 | [0,420 ; 0,452] | 0,82 pt | 1,13 (0,08) | 0,182 |
| Ciblage aléatoire | — | 0,001 | | 0,12 pt | — | — |

Différences appariées (S-Learner − autre, Qini normalisé) : significatives contre T-LGBM (+0,072), logit (+0,039), DR (+0,021), Causal Forest (+0,018), T-logistique (+0,016) ; **non significatives** contre X-Learner (+0,014 [−0,010 ; 0,038]) et R-Learner (+0,016 [−0,000 ; 0,031]).

Lecture :
1. **Tous les modèles battent très largement le hasard** : l'uplift moyen dans le top 10 % (≈ 0,85 pt) vaut **8,6 fois l'ATE**.
2. Le T-Learner LightGBM est le moins bon et le plus instable : deux modèles séparés, dont un sur seulement 15 % des données, produisent des CATE **trop dispersés** (pente BLP 0,50 : les effets prédits sont deux fois trop grands en écart) et 17 % de CATE négatifs artificiels.
3. Le S-Learner gagne de peu : contre l'intuition théorique (il peut « ignorer » T), il fonctionne ici car l'effet est presque **multiplicatif** de la probabilité de base, structure qu'un modèle unique avec T capture bien.
4. Les learners orthogonalisés (R, DR) et la Causal Forest sont **les mieux calibrés** (pente BLP ≈ 1) : leurs valeurs prédites sont directement interprétables comme effets, alors que le S-Learner classe mieux mais sous-estime légèrement la dispersion.
5. Logistique vs LightGBM : la non-linéarité aide pour le S-Learner, mais la T-logistique régularisée fait mieux que la T-LightGBM. **La régularisation compte plus que la complexité.**

### 6.3 Corrélation des classements

Corrélation de Spearman des CATE entre modèles : 0,31 à 0,97. R et DR sont quasi identiques (0,97) ; le X-Learner et le logit divergent le plus (0,31). Les modèles s'accordent sur le **haut** du classement (où se trouve l'effet) et divergent sur les 80 % restants, où l'effet est quasi nul et l'ordre n'a pas d'importance.

## Chapitre 7 — Interprétabilité causale et robustesse

### 7.1 GATE par décile (S-Learner, test, score AIPW)

| Décile | CATE prédit | GATE observé | IC 95 % |
|---|---|---|---|
| D1–D7 | 0,001 à 0,006 pt | −0,000 à 0,007 pt | tous contiennent 0 ou presque |
| D8 | 0,015 pt | 0,020 pt | [0,000 ; 0,040] |
| D9 | 0,056 pt | 0,073 pt | [0,041 ; 0,104] |
| **D10** | **0,874 pt** | **0,872 pt** | **[0,758 ; 0,986]** |

- D10 − D1 = **+0,87 pt** (IC bootstrap [0,76 ; 0,97]) ; test d'égalité des 10 GATE : χ²(9), p < 10⁻⁴⁶.
- Le décile D10 représente **88 % de l'effet total** de la campagne.
- Prédit et observé coïncident remarquablement (Spearman des 10 déciles 0,85 ; D10 prédit 0,874 vs observé 0,872).
- Aucun groupe de **sleeping dogs** n'est détecté : aucun décile n'a d'effet significativement négatif.

### 7.2 Calibration et test d'hétérogénéité (BLP)

Régression du score AIPW du test sur (τ̂ − moyenne τ̂) : l'ordonnée à l'origine ≈ ATE (0,099 pt) ; la pente teste l'hétérogénéité (> 0) et la calibration (= 1). Les 8 pentes sont > 0 avec p < 10⁻⁹ **après correction de Holm** (8 tests). Les pentes de X, R, DR, S et Causal Forest ne diffèrent pas significativement de 1 ; logit, T-logistique et T-LGBM sont sur-dispersés (pente < 1). La courbe TOC (RATE) confirme : AUTOC 0,27 à 0,31 pt selon le modèle.

Le test direct de différence entre groupes (et non « significatif ici, pas là ») est appliqué partout : D10 − D1, test χ² d'égalité, Wald joint des 12 interactions du logit (χ²(12) = 57,7, p = 6·10⁻⁸).

### 7.3 Quelles variables portent l'hétérogénéité ?

- **SHAP** (DR-Learner, 30 000 individus du test) : f4, f3, f10, f9, f11 dominent ; f1, f5, f7 sont quasi nulles.
- **Causal Forest** (importance de découpage) : f8, f9, f3, f10.
- Les deux classements diffèrent : les variables anonymisées sont corrélées et se substituent ; on retient le **groupe** {f3, f4, f8, f9, f10} plutôt qu'une variable isolée.
- **Arbre de synthèse** (profondeur 3, ajusté sur les prédictions de *validation*, GATE mesurés sur le *test*) :

| Segment | Part | Effet prédit | GATE observé (test) | IC 95 % |
|---|---|---|---|---|
| f4 > 10,655 | **4,3 %** | 1,51 pt | **1,63 pt** | [1,38 ; 1,88] |
| f4 ≤ 10,655, f9 > 26,28, f3 ≤ 4,29 | 3,0 % | 0,49 pt | 0,55 pt | [0,42 ; 0,67] |
| f4 ≤ 10,655, f9 > 26,28, f3 > 4,29 | 4,0 % | 0,09 pt | 0,06 pt | [−0,01 ; 0,13] |
| f4 ≤ 10,655, f9 ≤ 26,28, f8 ≤ 3,92 | 17,5 % | 0,05 pt | 0,05 pt | [0,03 ; 0,07] |
| f4 ≤ 10,655, f9 ≤ 26,28, f8 > 3,92 | **71,2 %** | 0,004 pt | **0,008 pt** | [0,004 ; 0,011] |

Une **règle d'une seule condition** isole 4,3 % de la population avec un effet **16 fois** supérieur à l'ATE, et les 71 % restants n'ont quasiment aucun effet. L'arbre n'explique que 30 % de la variance des CATE prédits, mais l'essentiel de la valeur de ciblage.

**Précautions** : (i) SHAP et l'arbre expliquent les **prédictions** du modèle de CATE, pas un mécanisme causal ; (ii) f0 à f11 sont anonymisées : on peut dire que « f4 contribue à l'hétérogénéité prédite », pas que f4 est un revenu, un âge ou un comportement.

### 7.4 Stabilité

| Diagnostic | T-Learner LGBM | DR-Learner LGBM |
|---|---|---|
| Qini normalisé sur 3 ré-entraînements (50 % du train, graines différentes) | 0,373 ± 0,018 | **0,426 ± 0,003** |
| Corrélation de Spearman moyenne des CATE entre runs | 0,60 | **0,87** |
| Jaccard moyen du top 10 % | 0,66 | **0,77** |
| D10 − D1 | 0,72 ± 0,03 pt | 0,83 ± 0,00 pt |

Le D10 du modèle retenu se retrouve dans deux moitiés indépendantes du test (0,83 pt et 0,91 pt). Les learners orthogonalisés sont nettement plus stables que le T-Learner.

## Chapitre 8 — Optimisation de la politique de ciblage

### 8.1 Valeur hors échantillon (test, estimateur doublement robuste, pour 1 M d'utilisateurs)

| Politique | Population traitée | Conversions incrémentales | IC 95 % | Part de « Treat All » |
|---|---|---|---|---|
| Treat None | 0 % | 0 | référence | 0 % |
| Uplift (S-Learner) | 5 % | 791 | [689 ; 903] | **80 %** |
| Uplift (S-Learner) | 10 % | 872 | [762 ; 992] | 88 % |
| Uplift (S-Learner) | 20 % | 945 | [831 ; 1 064] | 95 % |
| Uplift (S-Learner) | 30 % | 965 | [852 ; 1 090] | 97 % |
| Réponse P(Y = 1 \| T = 1, X) | 10 % | 888 | [784 ; 1 010] | 89 % |
| Aléatoire | 10 % | 96 | [55 ; 136] | 10 % |
| Treat All | 100 % | 994 | [872 ; 1 123] | 100 % |

Les estimations IPW donnent les mêmes ordres de grandeur (978 pour Treat All). Valeur IPW : V(π) = E[Y·(T·π/e(x) + (1 − T)(1 − π)/(1 − e(x)))] ; DR : ajout des prédictions μ₀, μ₁.

### 8.2 Uplift ou modèle de réponse ?

Pour la conversion, le classement par uplift et le classement par probabilité de conversion sont **quasi identiques** (Spearman 0,99 ; 91 à 98 % des individus ciblés en commun). Aucune différence de conversions incrémentales n'est significative, quelle que soit la part ciblée (par exemple à 10 % : −16 pour 1 M [−34 ; +2]). L'explication est visible par décile de réponse : l'effet relatif est à peu près constant (≈ +40 à +70 % du taux de base), donc l'effet absolu est **proportionnel** à la conversion de base. Les *sure things* au sens strict n'existent pas ici : les individus à forte conversion sont aussi ceux qui réagissent le plus.

Pour la **visite**, la situation est différente (Spearman 0,79) : à 5 % de population ciblée, l'uplift (X-Learner) génère **+1 486 visites incrémentales pour 1 M** de plus que le modèle de réponse [1 232 ; 1 739], et +687 [438 ; 936] à 10 %. Le décile de réponse le plus élevé (37 % de visite) a un effet relatif de +16 % seulement, contre +26 % pour D8–D9 : les gros visiteurs habituels sont en partie des *sure things*. Au-delà de 20 % de population, les deux scores se valent (le modèle de réponse est même légèrement meilleur à 30 % : −187 [−363 ; −10]).

**Conclusion** : l'uplift n'est pas « toujours meilleur » ; il est indispensable pour **savoir** si le ciblage par appétence est sous-optimal, et il l'est ici pour la visite mais pas pour la conversion.

### 8.3 Simulation économique (hypothèses, pas un ROI)

Criteo ne fournit ni coût ni valeur de conversion. En supposant un coût par utilisateur traité c ∈ {0,001 ; 0,002 ; 0,005} et une valeur par conversion incrémentale v ∈ {1 ; 2 ; 5} (unités arbitraires), la politique optimale est toujours un **ciblage partiel de 5 à 20 %** ; « tout traiter » devient déficitaire dès que c/v dépasse ≈ 0,001 (point mort de Treat All : coût par utilisateur égal à 0,001 × valeur d'une conversion). Le dashboard permet de faire varier c et v.

## Chapitre 9 — Extension : effet de l'exposition réelle (variables instrumentales)

`treatment` instrumente `exposure` :

| Hypothèse | Vérification |
|---|---|
| Pertinence | 1ᵉʳ étage : P(exposé \| T = 1) = 3,6 %, P(exposé \| T = 0) = 0 ; F ≈ 443 000 |
| Indépendance | affectation randomisée (conditionnellement à e(x), §3.3) |
| Restriction d'exclusion | l'affectation n'agit que via l'affichage : plausible mais **non testable** (ex. : enchère gagnée sans rendu visible) |
| Monotonicité | automatique : aucun témoin exposé (non-respect unilatéral), donc pas de defiers |

| Résultat | ITT | LATE (VI, pondéré e(x)) | IC 95 % | Comparaison naïve exposés − non exposés |
|---|---|---|---|---|
| Conversion | 0,098 pt | **2,79 pts** | [2,59 ; 3,00] | 5,25 pts |
| Visite | 0,740 pt | **21,0 pts** | [20,1 ; 21,9] | 37,9 pts |

Avec non-respect unilatéral, le LATE est l'effet moyen **sur les individus effectivement exposés** (Bloom). La comparaison naïve **surestime cet effet de 88 % (conversion) et 80 % (visite)** : les individus qui gagnent l'enchère sont plus actifs. C'est l'illustration la plus nette de la différence entre corrélation et causalité dans ce projet.

## Chapitre 10 — Résultat secondaire : la visite

| Modèle | Qini norm. (valid) | Qini norm. (test) | IC 95 % | Uplift@10 % | Pente BLP (SE) |
|---|---|---|---|---|---|
| Logit interactions | 0,388 | 0,398 | [0,373 ; 0,424] | 5,85 pts | 0,96 (0,03) |
| S-Learner LGBM | 0,423 | 0,434 | [0,416 ; 0,451] | 6,14 pts | 1,00 (0,03) |
| T-Learner Logistique | 0,379 | 0,393 | [0,365 ; 0,422] | 5,91 pts | 0,99 (0,03) |
| T-Learner LGBM | 0,400 | 0,385 | [0,354 ; 0,408] | 5,67 pts | 0,81 (0,03) |
| **X-Learner LGBM (retenu)** | **0,439** | **0,429** | **[0,408 ; 0,457]** | 6,08 pts | 1,02 (0,03) |
| R-Learner LGBM | 0,431 | 0,437 | [0,416 ; 0,461] | 6,11 pts | 1,05 (0,03) |
| DR-Learner LGBM | 0,422 | 0,438 | [0,421 ; 0,459] | 6,15 pts | 1,06 (0,03) |
| Causal Forest | 0,424 | 0,430 | [0,418 ; 0,446] | 5,72 pts | 1,20 (0,04) |

- ITT visite ajusté : +0,74 pt (AIPW test 0,738 [0,692 ; 0,784]) ; uplift dans le top 10 % : ≈ 6,1 pts, soit **8,3 fois** l'ATE.
- Les méta-learners X, R, DR, S et la Causal Forest sont à égalité statistique (différences appariées non significatives) ; ils battent le logit (+0,031) et les deux T-Learners (+0,036 et +0,045).
- L'hétérogénéité est **moins concentrée** que pour la conversion : GATE croissant de façon régulière de D2 (0,00 pt) à D9 (0,69 pt) et D10 (5,87 pts [5,54 ; 6,21]). D10 porte ≈ 80 % de l'effet.
- Politique (X-Learner) : 5 % ciblés → 4 732 visites incrémentales pour 1 M (64 % de Treat All = 7 379), 10 % → 5 874 (80 %), 20 % → 6 568 (89 %).
- **Les deux résultats partagent une même structure d'hétérogénéité** : corrélation de Spearman entre le CATE conversion et le CATE visite de 0,58 (T-LGBM) à 0,89 (T-logistique), 0,87 pour le S-Learner.

## Chapitre 11 — Robustesse

| Analyse | Conversion | Visite | Conclusion |
|---|---|---|---|
| Différence brute (test) | 0,115 pt | 1,034 pt | biaisée par la composition de la base |
| AIPW, e constant = 0,85 | 0,100 [0,088 ; 0,111] | 0,730 [0,686 ; 0,773] | l'ajustement par μ(x) corrige l'essentiel |
| AIPW, e(x) estimé | 0,099 [0,087 ; 0,112] | 0,738 [0,692 ; 0,784] | estimation retenue |
| IPW, e(x) estimé | 0,098 | 0,749 | cohérent |
| Logistique vs LightGBM | T-logistique > T-LGBM ; S-LGBM meilleur | idem | la non-linéarité aide surtout dans un modèle unique bien régularisé |
| S / T / X / R / DR / CF | Qini 0,38 à 0,46 | 0,39 à 0,44 | conclusions identiques quel que soit le learner |
| Ré-entraînements (3 × 50 % du train) | Qini DR 0,426 ± 0,003 | — | stable |
| Deux moitiés indépendantes du test | D10 = 0,83 et 0,91 pt | — | structure reproductible |
| Multiplicité | 8 tests BLP et 8 tests D10 − D1, correction de Holm | idem | tous restent significatifs |
| Pondération des courbes | Qini pondéré 1/e(x) vs non pondéré : 0,456 vs 0,408 (S-Learner) | — | même classement des modèles |

Point de vigilance documenté : plusieurs learners (R, DR) prédisent une **valeur plancher commune** pour plus de la moitié des individus, et le fichier Criteo n'est pas dans un ordre aléatoire. Un tri stable plaçait alors les ex aequo dans l'ordre du fichier et faisait tomber leur Qini à ≈ 0 ; le départage aléatoire des ex aequo, désormais systématique, rétablit des valeurs cohérentes avec le BLP et les GATE. C'est un exemple concret de la nécessité de préciser les conventions de calcul du Qini.

## Chapitre 12 — Limites

- **Variables anonymisées** : aucune interprétation économique des facteurs d'hétérogénéité.
- **Publicité numérique**, pas produits bancaires : la méthode se transpose, pas les chiffres.
- **CATE ≠ effet individuel** : seule la validation par groupes (GATE, BLP) est possible.
- **Conversions rares** (0,29 %) : les GATE des déciles faibles sont imprécis en relatif.
- **Agrégation de plusieurs tests** sans identifiant : l'ajustement par e(x) suppose que X capte la composition des tests ; les estimateurs ajustés convergent, ce qui est rassurant mais pas une preuve.
- **SUTVA / spillovers** non testables (un témoin peut voir la publicité ailleurs) : l'ITT est alors une borne inférieure de l'effet « pur ».
- **Généralisation** : à valider sur une autre campagne / période avant tout déploiement.
- **Licence CC BY-NC-SA 4.0** : citation de Criteo, usage non commercial, données brutes non redistribuées.

## Chapitre 13 — Conclusion et transposition bancaire

1. La campagne a un effet causal positif modeste en moyenne (+0,10 pt, +51 %) mais **extrêmement concentré** : un dixième de la population porte près de 90 % de l'effet.
2. La validation de l'expérience n'est pas une formalité : sur cette base, elle révèle un biais de composition qui fausse de 17 à 40 % l'estimation naïve.
3. Les méta-learners modernes (X, R, DR, Causal Forest) et un S-Learner bien régularisé donnent des classements de qualité équivalente ; les R / DR-Learners sont les mieux calibrés et les plus stables.
4. Transposition CIH Bank : pour une campagne de cartes ou de crédit à la consommation, le même protocole exige **un groupe témoin aléatoire** (sinon pas d'effet causal), une validation d'équilibre, puis un ciblage sur l'uplift et non sur l'appétence — en particulier pour éviter de solliciter des clients qui auraient souscrit sans campagne (coût d'opportunité, pression commerciale) ou des « sleeping dogs » (risque d'attrition, enjeu de conformité).

## Reproductibilité

```
pip install -r requirements.txt
# placer criteo-research-uplift-v2.1.csv.gz dans data/raw/
python run_pipeline.py            # ≈ 3 h sur 4 CPU / 15 Go
python run_pipeline.py --synthetic --fast   # test rapide du code sur données simulées
pytest -q
streamlit run dashboard/app.py
```

Références : Diemert et al. (2018, 2021), *A Large Scale Benchmark for Uplift Modeling* (Criteo AI Lab) ; Künzel et al. (2019) X-Learner ; Nie & Wager (2021) R-Learner ; Kennedy (2023) DR-Learner ; Wager & Athey (2018), Athey et al. (2019) Causal Forest ; Chernozhukov et al. (2018) BLP / GATES ; Yadlowsky et al. (2021) RATE ; Lin (2013) ajustement par régression ; Radcliffe (2007) Qini.
