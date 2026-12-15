"""Phase 1 — Validation du mécanisme expérimental (comparabilité traité / témoin)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C


def smd_table(df: pd.DataFrame) -> pd.DataFrame:
    """Différences moyennes standardisées + rapport de variances + KS (échantillon complet)."""
    t = df[C.TREATMENT].values == 1
    rows = []
    for f in C.FEATURES:
        x1, x0 = df.loc[t, f].values.astype("float64"), df.loc[~t, f].values.astype("float64")
        m1, m0, v1, v0 = x1.mean(), x0.mean(), x1.var(ddof=1), x0.var(ddof=1)
        smd = (m1 - m0) / np.sqrt((v1 + v0) / 2)
        ks = stats.ks_2samp(x1, x0, method="asymp")
        rows.append(dict(variable=f, mean_treated=m1, mean_control=m0, sd_treated=np.sqrt(v1),
                         sd_control=np.sqrt(v0), smd=smd, abs_smd=abs(smd), variance_ratio=v1 / v0,
                         ks_stat=ks.statistic, ks_pvalue=ks.pvalue,
                         status=("équilibré" if abs(smd) < 0.1 else "à examiner" if abs(smd) < 0.2
                                 else "déséquilibre notable")))
    return pd.DataFrame(rows)


def quantile_table(df: pd.DataFrame, qs=(0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99)) -> pd.DataFrame:
    g = df.groupby(C.TREATMENT)[C.FEATURES].quantile(list(qs)).unstack(0)
    out = []
    for f in C.FEATURES:
        for q in qs:
            out.append(dict(variable=f, quantile=q, control=g.loc[q, (f, 0)], treated=g.loc[q, (f, 1)]))
    return pd.DataFrame(out)


def propensity_diagnostic(df: pd.DataFrame, n: int = C.N_PROPENSITY_DIAG, seed: int = C.SEED,
                          n_perm: int = 20) -> dict:
    """Peut-on prédire l'affectation à partir de X ? AUC hors échantillon + distribution de référence
    obtenue en permutant T (ce que donnerait une affectation purement aléatoire)."""
    s = df.sample(n=min(n, len(df)), random_state=seed)
    X, t = s[C.FEATURES].values, s[C.TREATMENT].values
    Xtr, Xte, ttr, tte = train_test_split(X, t, test_size=0.3, random_state=seed, stratify=t)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    lr.fit(Xtr, ttr)
    p = lr.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(tte, p)
    # AUC de référence sous H0 (T permuté) : modèle identique, cibles permutées
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        tp = rng.permutation(ttr)
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(Xtr, tp)
        null.append(roc_auc_score(rng.permutation(tte), m.predict_proba(Xte)[:, 1]))
    # Gradient boosting : détecte une dépendance non linéaire éventuelle
    import lightgbm as lgb
    gb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                            min_child_samples=500, n_jobs=4, verbose=-1, random_state=seed)
    gb.fit(Xtr, ttr)
    pg = gb.predict_proba(Xte)[:, 1]
    auc_gb = roc_auc_score(tte, pg)
    coefs = lr[-1].coef_.ravel()
    return dict(
        n_used=int(len(s)), auc_logistic=float(auc), auc_lightgbm=float(auc_gb),
        auc_null_mean=float(np.mean(null)), auc_null_p99=float(np.quantile(null, 0.99)),
        p_hat_logistic=p, p_hat_lightgbm=pg, t_test=tte,
        coef_std=dict(zip(C.FEATURES, map(float, coefs))),
        importance_lgbm=dict(zip(C.FEATURES, map(int, gb.feature_importances_))),
        p_hat_quantiles={q: float(np.quantile(pg, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)},
    )


def post_randomisation_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Menaces post-randomisation : non-respect (exposure), attrition, cohérence des résultats."""
    g = df.groupby(C.TREATMENT)
    rows = []
    for t, d in g:
        rows.append(dict(
            group="traité" if t == 1 else "témoin", n=len(d), share=len(d) / len(df),
            exposure_rate=d[C.EXPOSURE].mean(), visit_rate=d["visit"].mean(),
            conversion_rate=d["conversion"].mean(),
            conversion_given_visit=d.loc[d["visit"] == 1, "conversion"].mean(),
            conversion_without_visit=int(((d["conversion"] == 1) & (d["visit"] == 0)).sum()),
            missing_values=int(d[C.FEATURES].isna().sum().sum()),
        ))
    return pd.DataFrame(rows)


def exposure_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Les exposés (parmi les traités) diffèrent-ils des non-exposés ? -> exposure n'est pas randomisée."""
    d = df[df[C.TREATMENT] == 1]
    e = d[C.EXPOSURE].values == 1
    rows = []
    for f in C.FEATURES:
        x1, x0 = d.loc[e, f].values.astype("float64"), d.loc[~e, f].values.astype("float64")
        rows.append(dict(variable=f, smd_exposed_vs_not=(x1.mean() - x0.mean()) / np.sqrt((x1.var() + x0.var()) / 2)))
    out = pd.DataFrame(rows)
    out["conversion_exposed"] = d.loc[e, "conversion"].mean()
    out["conversion_not_exposed"] = d.loc[~e, "conversion"].mean()
    return out
