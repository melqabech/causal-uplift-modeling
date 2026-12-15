"""Phase 2 — Identification et estimation de l'effet moyen (ITT) : références économétriques."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from . import config as C


def diff_in_means(y: np.ndarray, t: np.ndarray, alpha: float = 0.05) -> dict:
    y1, y0 = y[t == 1], y[t == 0]
    p1, p0, n1, n0 = y1.mean(), y0.mean(), len(y1), len(y0)
    d = p1 - p0
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)            # Neyman (variances non poolées)
    z = stats.norm.ppf(1 - alpha / 2)
    pp = (y1.sum() + y0.sum()) / (n1 + n0)                               # test z à variance poolée sous H0
    z_stat = d / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
    return dict(n_treated=int(n1), n_control=int(n0), rate_treated=p1, rate_control=p0, ate=d,
                se=se, ci_low=d - z * se, ci_high=d + z * se, relative_lift=d / p0,
                rr=p1 / p0, z_stat=z_stat, p_value=2 * stats.norm.sf(abs(z_stat)))


def logit_ate(df: pd.DataFrame, outcome: str, adjusted: bool) -> dict:
    """Logit avec indicatrice de traitement (ajusté ou non sur X). L'effet est lu sur l'échelle des
    probabilités : différence de risques prédits moyenne E[p(1,X) - p(0,X)] (g-computation)."""
    cols = [C.TREATMENT] + (C.FEATURES if adjusted else [])
    X = sm.add_constant(df[cols].astype("float64"))
    m = sm.Logit(df[outcome].values, X).fit(disp=0, maxiter=200)
    X1, X0 = X.copy(), X.copy()
    X1[C.TREATMENT], X0[C.TREATMENT] = 1.0, 0.0
    p1, p0 = m.predict(X1), m.predict(X0)
    rd = float(np.mean(p1 - p0))
    # Erreur standard de la différence de risques par méthode delta
    g1 = (p1 * (1 - p1)).values[:, None] * X1.values
    g0 = (p0 * (1 - p0)).values[:, None] * X0.values
    grad = (g1 - g0).mean(axis=0)
    se = float(np.sqrt(grad @ m.cov_params().values @ grad))
    return dict(model="logit ajusté" if adjusted else "logit simple", beta_T=float(m.params[C.TREATMENT]),
                se_beta_T=float(m.bse[C.TREATMENT]), odds_ratio=float(np.exp(m.params[C.TREATMENT])),
                risk_difference=rd, se_rd=se, ci_low=rd - 1.96 * se, ci_high=rd + 1.96 * se,
                pseudo_r2=float(m.prsquared))


def lin_regression_adjustment(df: pd.DataFrame, outcome: str) -> dict:
    """Estimateur de Lin (2013) : MCO de Y sur T, X centré et T×X centré, erreurs HC2.
    Sous randomisation, sans biais asymptotique et au moins aussi précis que la différence de moyennes."""
    Xc = df[C.FEATURES].astype("float64")
    Xc = Xc - Xc.mean()
    t = df[C.TREATMENT].astype("float64")
    Z = pd.concat([t.rename("T"), Xc, Xc.mul(t, axis=0).add_suffix("_xT")], axis=1)
    m = sm.OLS(df[outcome].astype("float64").values, sm.add_constant(Z)).fit(cov_type="HC1")
    b, se = float(m.params["T"]), float(m.bse["T"])
    return dict(model="Lin (MCO + interactions centrées, HC1)", ate=b, se=se, ci_low=b - 1.96 * se,
                ci_high=b + 1.96 * se)


def aipw_ate(y, t, mu0, mu1, e) -> dict:
    """AIPW / doublement robuste. e peut être constant (randomisation) ou estimé (robustesse)."""
    psi = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
    ate, se = psi.mean(), psi.std(ddof=1) / np.sqrt(len(psi))
    return dict(ate=float(ate), se=float(se), ci_low=float(ate - 1.96 * se), ci_high=float(ate + 1.96 * se))


def att_from_rct(y, t) -> dict:
    """Sous randomisation, ATT = ATE = ITT (identifiés par la différence de moyennes)."""
    return diff_in_means(y, t)


def ipw_hajek(y, t, e) -> dict:
    """IPW normalisé (Hájek) avec e(x) estimé ; SE par linéarisation (fonction d'influence)."""
    w1, w0 = t / e, (1 - t) / (1 - e)
    m1, m0 = np.sum(w1 * y) / np.sum(w1), np.sum(w0 * y) / np.sum(w0)
    n = len(y)
    infl = w1 * (y - m1) / np.mean(w1) - w0 * (y - m0) / np.mean(w0)
    se = infl.std(ddof=1) / np.sqrt(n)
    d = m1 - m0
    return dict(ate=float(d), se=float(se), ci_low=float(d - 1.96 * se), ci_high=float(d + 1.96 * se),
                rate_treated=float(m1), rate_control=float(m0))


def post_stratified(y, t, e, q=20) -> dict:
    """Différence de moyennes dans chaque strate de e(x), pondérée par la taille des strates."""
    s = pd.qcut(pd.Series(e).rank(method="first"), q, labels=False).values
    est, var = 0.0, 0.0
    for g in range(q):
        k = s == g
        r = diff_in_means(y[k], t[k])
        w = k.mean()
        est += w * r["ate"]
        var += w ** 2 * r["se"] ** 2
    se = np.sqrt(var)
    return dict(ate=float(est), se=float(se), ci_low=float(est - 1.96 * se), ci_high=float(est + 1.96 * se))
