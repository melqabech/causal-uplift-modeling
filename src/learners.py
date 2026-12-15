"""Phase 3 — Estimation des effets hétérogènes (CATE) : méta-learners et Causal Forest.

Notations : X caractéristiques, T affectation (0/1), Y résultat binaire,
mu_t(x) = E[Y | T=t, X=x], e = P(T=1) (constante connue dans un RCT), m(x) = E[Y | X=x].
Tous les learners exposent fit(...) et predict(X) -> tau_hat(X) (différence de probabilités).
Les jeux de validation servent à l'arrêt précoce et à la sélection, jamais le test.
"""
from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C


# ----------------------------------------------------------------------------- modèles de base
def lgbm_clf(params=None, seed=C.SEED):
    p = {"random_state": seed, **C.LGBM_BASE, **(params or {})}
    return lgb.LGBMClassifier(**p)


def lgbm_reg(params=None, seed=C.SEED):
    p = {**C.LGBM_BASE, "num_leaves": 15, "min_child_samples": 5000, "learning_rate": 0.03,
         "random_state": seed, **(params or {})}
    return lgb.LGBMRegressor(**p)


def fit_clf(model, X, y, Xv=None, yv=None):
    if isinstance(model, lgb.LGBMClassifier) and Xv is not None:
        model.fit(X, y, eval_set=[(Xv, yv)], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        model.fit(X, y)
    return model


def fit_reg(model, X, y, Xv, yv, w=None, wv=None):
    model.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)],
              eval_sample_weight=None if wv is None else [wv],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def logistic(C_reg=1.0, penalty="l2"):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_reg, penalty=penalty, max_iter=500,
                                                              solver="lbfgs" if penalty == "l2" else "saga"))


def p1(model, X):
    return model.predict_proba(X)[:, 1]


class Propensity:
    """e(x) = P(T=1 | X=x). La base Criteo agrège plusieurs tests d'incrémentalité dont les ratios
    d'affectation diffèrent : e(x) n'est donc pas strictement constant. On l'estime (LightGBM) et on
    l'utilise dans tous les estimateurs pondérés / doublement robustes."""

    def __init__(self, seed=C.SEED, clip=(0.02, 0.98)):
        self.seed, self.clip = seed, clip

    def fit(self, X, t):
        self.m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=1000,
                                    n_jobs=4, verbose=-1, random_state=self.seed).fit(X, t)
        return self

    def predict(self, X):
        return np.clip(self.m.predict_proba(X)[:, 1], *self.clip)


# ----------------------------------------------------------------------------- learners
class SLearner:
    name = "S-Learner (LightGBM)"

    def __init__(self, params=None):
        self.params = params

    def _aug(self, X, t):
        return np.column_stack([X, t])

    def fit(self, X, t, y, Xv, tv, yv, **_):
        self.m = fit_clf(lgbm_clf(self.params), self._aug(X, t), y, self._aug(Xv, tv), yv)
        return self

    def predict_mu(self, X):
        n = len(X)
        return p1(self.m, self._aug(X, np.zeros(n))), p1(self.m, self._aug(X, np.ones(n)))

    def predict(self, X):
        mu0, mu1 = self.predict_mu(X)
        return mu1 - mu0


class TLearner:
    def __init__(self, base="lgbm", params0=None, params1=None, C_reg=1.0):
        self.base, self.params0, self.params1, self.C_reg = base, params0, params1, C_reg
        self.name = f"T-Learner ({'LightGBM' if base == 'lgbm' else 'Logistique L2'})"

    def _new(self, params):
        return lgbm_clf(params) if self.base == "lgbm" else logistic(self.C_reg)

    def fit(self, X, t, y, Xv, tv, yv, **_):
        self.m0 = fit_clf(self._new(self.params0), X[t == 0], y[t == 0], Xv[tv == 0], yv[tv == 0])
        self.m1 = fit_clf(self._new(self.params1), X[t == 1], y[t == 1], Xv[tv == 1], yv[tv == 1])
        return self

    def predict_mu(self, X):
        return p1(self.m0, X), p1(self.m1, X)

    def predict(self, X):
        mu0, mu1 = self.predict_mu(X)
        return mu1 - mu0


class XLearner:
    """Künzel et al. (2019). D1 = Y - mu0(X) chez les traités, D0 = mu1(X) - Y chez les témoins,
    tau(x) = g(x) * tau0(x) + (1 - g(x)) * tau1(x) avec g = e(x) (propension estimée)."""
    name = "X-Learner (LightGBM)"

    def __init__(self, tlearner: TLearner, prop: "Propensity", reg_params=None):
        self.tl, self.prop, self.reg_params = tlearner, prop, reg_params

    def fit(self, X, t, y, Xv, tv, yv, **_):
        mu0, mu1 = self.tl.predict_mu(X)
        mu0v, mu1v = self.tl.predict_mu(Xv)
        d1, d0 = y[t == 1] - mu0[t == 1], mu1[t == 0] - y[t == 0]
        d1v, d0v = yv[tv == 1] - mu0v[tv == 1], mu1v[tv == 0] - yv[tv == 0]
        self.tau1 = fit_reg(lgbm_reg(self.reg_params), X[t == 1], d1, Xv[tv == 1], d1v)
        self.tau0 = fit_reg(lgbm_reg(self.reg_params), X[t == 0], d0, Xv[tv == 0], d0v)
        return self

    def predict(self, X):
        g = self.prop.predict(X)
        return g * self.tau0.predict(X) + (1 - g) * self.tau1.predict(X)


def crossfit_nuisance(X, t, y, n_folds=2, params=None, seed=C.SEED):
    """Prédictions hors-fold de mu0, mu1, m et e (cross-fitting) sur l'échantillon d'entraînement."""
    mu0, mu1, m, e = (np.zeros(len(y)) for _ in range(4))
    strat = t * 2 + y
    for tr, te in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(X, strat):
        # arrêt précoce sur une petite partie du fold d'entraînement
        rng = np.random.default_rng(seed)
        es = rng.random(len(tr)) < 0.1
        a, b = tr[~es], tr[es]
        for grp, store in ((0, mu0), (1, mu1)):
            ia, ib = a[t[a] == grp], b[t[b] == grp]
            mod = fit_clf(lgbm_clf(params), X[ia], y[ia], X[ib], y[ib])
            store[te] = p1(mod, X[te])
        mod = fit_clf(lgbm_clf(params), X[a], y[a], X[b], y[b])
        m[te] = p1(mod, X[te])
        e[te] = Propensity(seed).fit(X[tr], t[tr]).predict(X[te])
    return mu0, mu1, m, e


class RLearner:
    """Nie & Wager (2021). Minimise sum[(Y - m(X)) - (T - e) tau(X)]^2 :
    régression de (Y - m)/(T - e) sur X avec poids (T - e)^2 (perte R)."""
    name = "R-Learner (LightGBM)"

    def __init__(self, reg_params=None):
        self.reg_params = reg_params

    def fit(self, X, t, y, Xv, tv, yv, nuis=None, nuis_v=None, **_):
        _, _, m, e = nuis
        _, _, mv, ev = nuis_v
        r, rv = t - e, tv - ev
        self.model = fit_reg(lgbm_reg(self.reg_params), X, (y - m) / r, Xv, (yv - mv) / rv,
                             w=r ** 2, wv=rv ** 2)
        return self

    def predict(self, X):
        return self.model.predict(X)


def dr_pseudo_outcome(y, t, mu0, mu1, e):
    return mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)


class DRLearner:
    """Kennedy (2023). Régression du pseudo-résultat doublement robuste (AIPW) sur X."""
    name = "DR-Learner (LightGBM)"

    def __init__(self, reg_params=None):
        self.reg_params = reg_params

    def fit(self, X, t, y, Xv, tv, yv, nuis=None, nuis_v=None, **_):
        mu0, mu1, _, e = nuis
        mu0v, mu1v, _, ev = nuis_v
        phi = dr_pseudo_outcome(y, t, mu0, mu1, e)
        phiv = dr_pseudo_outcome(yv, tv, mu0v, mu1v, ev)
        self.model = fit_reg(lgbm_reg(self.reg_params), X, phi, Xv, phiv)
        return self

    def predict(self, X):
        return self.model.predict(X)


class InteractionLogit:
    """Modèle 1 : logit P(Y=1) = a + b T + g'X + d'(T X), estimé par statsmodels (inférence)."""
    name = "Logit avec interactions T×X"

    def fit(self, X, t, y, *_, **__):
        import statsmodels.api as sm
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = self._design(X, t)
        self.res = sm.Logit(y, Z).fit(disp=0, maxiter=300, method="lbfgs")
        return self

    def _design(self, X, t):
        Xs = (X - self.mu) / self.sd
        return np.column_stack([np.ones(len(X)), t, Xs, Xs * t[:, None]])

    def predict(self, X):
        n = len(X)
        p_1 = self.res.predict(self._design(X, np.ones(n)))
        p_0 = self.res.predict(self._design(X, np.zeros(n)))
        return p_1 - p_0

    def interaction_table(self):
        import pandas as pd
        k = len(self.mu)
        names = ["const", "T"] + C.FEATURES + [f"T×{f}" for f in C.FEATURES]
        tab = pd.DataFrame({"term": names, "coef": self.res.params, "se": self.res.bse,
                            "z": self.res.tvalues, "p_value": self.res.pvalues})
        # Test de Wald joint H0 : delta = 0 (aucune hétérogénéité linéaire sur l'échelle logit)
        R = np.zeros((k, len(names)))
        R[:, 2 + k:] = np.eye(k)
        w = self.res.wald_test(R, scalar=True)
        return tab, dict(wald_stat=float(w.statistic), df=k, p_value=float(w.pvalue))


class CausalForest:
    """Causal Forest (EconML CausalForestDML) sur un sous-échantillon, nuisances LightGBM."""
    name = "Causal Forest (EconML)"

    def __init__(self, n_estimators=200, min_samples_leaf=2000, seed=C.SEED):
        self.n_estimators, self.msl, self.seed = n_estimators, min_samples_leaf, seed

    def fit(self, X, t, y, *_, **__):
        from econml.dml import CausalForestDML
        self.model = CausalForestDML(
            model_y=lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                      min_child_samples=2000, verbose=-1, n_jobs=4),
            model_t=lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31,
                                       min_child_samples=1000, verbose=-1, n_jobs=4),   # e(x) estimée
            discrete_treatment=True, n_estimators=self.n_estimators, min_samples_leaf=self.msl,
            max_samples=0.45, honest=True, inference=True, cv=2, random_state=self.seed, n_jobs=4)
        self.model.fit(y.astype(float), t, X=X)
        return self

    def predict(self, X):
        return self.model.effect(X).ravel()

    @property
    def feature_importances_(self):
        return self.model.feature_importances_
