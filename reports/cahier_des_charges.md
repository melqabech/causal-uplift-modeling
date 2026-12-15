# Cahier des charges — Causal Uplift Modeling

## Questions de recherche
1. Quel est l'effet causal moyen (ITT) de l'affectation à une campagne publicitaire sur la conversion et la visite ?
2. Cet effet varie-t-il selon les caractéristiques des individus (CATE) ?
3. L'exploitation de cette hétérogénéité améliore-t-elle une politique de ciblage, hors échantillon ?

## Données
- Criteo Uplift Prediction Dataset, **version corrigée v2.1 : 13 979 592 lignes** (erratum Criteo : la v1 de 25,3 M lignes contenait une fuite permettant d'identifier l'annonceur).
- Licence CC BY-NC-SA 4.0 : citation obligatoire, usage non commercial, partage dans les mêmes conditions. Le fichier brut n'est pas redistribué dans ce dépôt.
- Variables : f0 à f11 (anonymisées), `treatment` (affectation), `exposure` (exposition effective), `visit`, `conversion`.

## Définitions
- Traitement principal **T = treatment** (affectation randomisée) → paramètre estimé : **ITT**. `exposure` est post-affectation (elle dépend de l'enchère) : jamais une variable explicative, utilisée seulement comme variable endogène dans l'extension VI.
- Résultat principal Y = conversion (0,29 %) ; résultat secondaire = visit (4,7 %).
- CATE τ(x) = E[Y(1) − Y(0) | X = x] : effet moyen pour des individus de caractéristiques x, pas l'effet individuel.

## Protocole
| Bloc | Part | Usage |
|---|---|---|
| Train | 50 % | ajustement des modèles, cross-fitting des nuisances |
| Validation | 20 % | arrêt précoce, Optuna, régularisation, **choix du modèle retenu** |
| Test | 30 % | **évaluation finale uniquement** (Qini, GATE, calibration, valeur de politique) |

Partition stratifiée sur (T, conversion, visit), la randomisation est donc préservée dans chaque bloc.

## Validation causale (5 phases)
1. Plan expérimental : SMD et love plot, distributions et KS, rapport de variances, prédictibilité de T (AUC vs permutation), menaces post-randomisation (non-respect, attrition, cohérence des résultats).
2. Identification : ITT par différence de moyennes, logit simple et ajusté (différence de risques), estimateur de Lin, IPW avec e(x) estimé.
3. Effets hétérogènes : logit avec interactions, S, T (logistique / LightGBM), X, R, DR-Learner, Causal Forest.
4. Interprétabilité et calibration : GATE par décile (score AIPW), test D10 − D1, BLP (pente = calibration et test d'hétérogénéité), RATE / TOC, SHAP, arbre de synthèse, dépendances partielles, stabilité (ré-entraînements, moitiés du test), correction de Holm.
5. Politique : Treat None / Treat All / ciblage top k % (uplift, réponse, aléatoire), valeur IPW et DR, IC bootstrap ; scénarios économiques **hypothétiques**.

## Hors périmètre / limites assumées
- Aucune interprétation métier de f0 à f11 (anonymisées).
- Résultats de publicité numérique : non transposables tels quels aux produits bancaires.
- Pas de ROI réel : coûts et valeurs de conversion sont des hypothèses de scénario.
