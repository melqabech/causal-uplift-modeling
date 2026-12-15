"""Interprétabilité du modèle de CATE : SHAP, arbre de synthèse, dépendance partielle.
Rappel : ces outils expliquent les PRÉDICTIONS de CATE, pas un mécanisme causal ; f0..f11 sont anonymisées."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

from . import config as C


def shap_values_tree(model, X):
    import shap
    expl = shap.TreeExplainer(model)
    return expl.shap_values(X)


def shap_importance(sv) -> pd.DataFrame:
    imp = np.abs(sv).mean(0)
    return (pd.DataFrame({"variable": C.FEATURES, "mean_abs_shap": imp})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))


def surrogate_tree(X, tau_hat, depth=3, min_leaf_frac=0.03):
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=int(min_leaf_frac * len(X)), random_state=C.SEED)
    tree.fit(X, tau_hat)
    r2 = tree.score(X, tau_hat)
    return tree, export_text(tree, feature_names=C.FEATURES, decimals=3), float(r2)


def leaf_gates(tree, X, y, t):
    """Effet EXPÉRIMENTAL (différence de moyennes) dans chaque feuille de l'arbre de synthèse, sur le test."""
    leaves = tree.apply(X)
    rows = []
    for lf in np.unique(leaves):
        s = leaves == lf
        ys, ts = y[s], t[s]
        p1, p0 = ys[ts == 1].mean(), ys[ts == 0].mean()
        se = np.sqrt(p1 * (1 - p1) / max(1, (ts == 1).sum()) + p0 * (1 - p0) / max(1, (ts == 0).sum()))
        rows.append(dict(leaf=int(lf), share=float(s.mean()), pred_tree=float(tree.tree_.value[lf].ravel()[0]),
                         obs_gate=p1 - p0, ci_low=p1 - p0 - 1.96 * se, ci_high=p1 - p0 + 1.96 * se))
    return pd.DataFrame(rows).sort_values("pred_tree", ascending=False)


def partial_dependence(predict, X, features, n_grid=20, n_rows=20_000, seed=C.SEED):
    rng = np.random.default_rng(seed)
    Xs = X[rng.choice(len(X), min(n_rows, len(X)), replace=False)].copy()
    out = {}
    for f in features:
        j = C.FEATURES.index(f)
        grid = np.unique(np.quantile(X[:, j], np.linspace(0.02, 0.98, n_grid)))
        vals = []
        for g in grid:
            Xg = Xs.copy()
            Xg[:, j] = g
            vals.append(float(np.mean(predict(Xg))))
        out[f] = (grid, np.array(vals))
    return out
