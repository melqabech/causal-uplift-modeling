"""Phase 4 — Évaluation des modèles d'uplift et validation de l'interprétabilité causale.

Conventions (à préciser car les implémentations du Qini / AUUC diffèrent) :
- les individus sont triés par uplift prédit décroissant ; phi = part de la population ciblée ;
- Qini(phi)   = Y_T(phi) - Y_C(phi) * N_T(phi) / N_C(phi)      (conversions incrémentales, échelle du groupe traité)
- Uplift(phi) = [Y_T(phi)/N_T(phi) - Y_C(phi)/N_C(phi)] * (N_T(phi) + N_C(phi))   (conversions incrémentales, population ciblée)
- "Qini normalisé" = moyenne sur phi de [Q(phi) - phi Q(1)] / Q(1) : 0 = ciblage aléatoire ;
  > 0 : le classement concentre l'effet. AUUC normalisée définie de la même façon sur Uplift(phi).
- Les métriques scikit-uplift (qini_auc_score, uplift_auc_score) sont reportées en contrôle croisé.
Les intervalles de confiance utilisent un bootstrap à poids de Poisson, apparié entre modèles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

GRID = np.linspace(0.01, 1.0, 100)


def rank_order(v, seed=0):
    """Ordre décroissant de v avec départage ALÉATOIRE des ex aequo. Indispensable : certains learners
    prédisent une valeur plancher identique pour une large part de la population, et le fichier Criteo
    n'est pas dans un ordre aléatoire ; un tri stable mettrait alors les ex aequo dans l'ordre du fichier."""
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(len(v)), -np.asarray(v)))


def quantile_labels(v, q=10, seed=0):
    """Groupes de taille égale (0 = plus faible) avec départage aléatoire des ex aequo."""
    rng = np.random.default_rng(seed)
    n = len(v)
    o = np.lexsort((rng.random(n), np.asarray(v)))
    lab = np.empty(n, dtype=int)
    lab[o] = np.arange(n) * q // n
    return lab


def _cum(order, y, t, w):
    yo, to, wo = y[order], t[order], w[order]
    return (np.cumsum(wo * yo * to), np.cumsum(wo * yo * (1 - to)),
            np.cumsum(wo * to), np.cumsum(wo * (1 - to)))


def curves(order, y, t, w=None, grid=GRID):
    n = len(y)
    w = np.ones(n) if w is None else w
    yt, yc, nt, nc = _cum(order, y, t, w)
    idx = np.clip((grid * n).astype(int) - 1, 0, n - 1)
    yt, yc, nt, nc = yt[idx], yc[idx], nt[idx], nc[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        qini = yt - yc * np.where(nc > 0, nt / nc, 0)
        upl = (np.where(nt > 0, yt / nt, 0) - np.where(nc > 0, yc / nc, 0)) * (nt + nc)
    return qini, upl


def summary_metrics(order, y, t, w=None, grid=GRID, ks=(0.1, 0.2, 0.3)):
    qini, upl = curves(order, y, t, w, grid)
    qn = np.mean(qini - grid * qini[-1]) / qini[-1]
    un = np.mean(upl - grid * upl[-1]) / upl[-1]
    out = {"qini_norm": qn, "auuc_norm": un}
    n = len(y)
    w = np.ones(n) if w is None else w
    for k in ks:
        top = order[: int(k * n)]
        yt, tt, wt = y[top], t[top], w[top]
        r1 = np.sum(wt * yt * tt) / np.sum(wt * tt)
        r0 = np.sum(wt * yt * (1 - tt)) / np.sum(wt * (1 - tt))
        out[f"uplift@{int(k*100)}"] = r1 - r0
    return out


def ipw_weights(t, e):
    """Poids de Hájek 1/e(x) (traités) et 1/(1-e(x)) (témoins) : neutralisent les différences de ratio
    d'affectation entre les tests agrégés dans Criteo. Avec e constant, les courbes sont inchangées."""
    return np.where(t == 1, 1 / e, 1 / (1 - e))


def bootstrap_metrics(preds: dict, y, t, n_boot=200, seed=0, w0=None):
    """Bootstrap apparié (mêmes poids pour tous les modèles) -> IC et différences entre modèles."""
    rng = np.random.default_rng(seed)
    orders = {k: rank_order(v) for k, v in preds.items()}
    w0 = np.ones(len(y)) if w0 is None else w0
    rows = []
    for b in range(n_boot):
        w = rng.poisson(1.0, len(y)) * w0
        for k, o in orders.items():
            rows.append({"model": k, "b": b, **summary_metrics(o, y, t, w)})
    return pd.DataFrame(rows)


def metrics_table(preds: dict, y, t, boot: pd.DataFrame | None = None, w0=None):
    rows = []
    for k, v in preds.items():
        o = rank_order(v)
        r = {"model": k, **summary_metrics(o, y, t, w0)}
        try:
            from sklift.metrics import qini_auc_score, uplift_auc_score
            r["sklift_qini_auc"] = qini_auc_score(y, v, t)
            r["sklift_uplift_auc"] = uplift_auc_score(y, v, t)
        except Exception:  # pragma: no cover
            pass
        if boot is not None:
            bb = boot[boot.model == k]
            for m in ("qini_norm", "auuc_norm", "uplift@10", "uplift@30"):
                r[f"{m}_lo"], r[f"{m}_hi"] = np.quantile(bb[m], [0.025, 0.975])
        rows.append(r)
    return pd.DataFrame(rows)


def paired_difference(boot: pd.DataFrame, ref: str, metric="qini_norm"):
    piv = boot.pivot(index="b", columns="model", values=metric)
    rows = []
    for k in piv.columns:
        if k == ref:
            continue
        d = piv[ref] - piv[k]
        rows.append(dict(reference=ref, other=k, metric=metric, diff_mean=d.mean(),
                         ci_low=d.quantile(0.025), ci_high=d.quantile(0.975),
                         p_boot=2 * min((d <= 0).mean(), (d >= 0).mean())))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- GATE & calibration
def gate_by_quantile(tau_hat, y, t, phi=None, q=10):
    """GATE expérimental par décile de CATE prédit (D1 = plus faible, D10 = plus fort).
    obs_gate = moyenne du score AIPW phi dans le décile (doublement robuste, e(x) estimé) si phi est
    fourni, sinon différence de moyennes ; naive_diff = différence de moyennes brute (référence)."""
    ranks = quantile_labels(tau_hat, q)
    rows = []
    for g in range(q):
        s = ranks == g
        ys, ts = y[s], t[s]
        p1, p0 = ys[ts == 1].mean(), ys[ts == 0].mean()
        n1, n0 = (ts == 1).sum(), (ts == 0).sum()
        se_n = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
        if phi is not None:
            est, se = float(phi[s].mean()), float(phi[s].std(ddof=1) / np.sqrt(s.sum()))
        else:
            est, se = p1 - p0, se_n
        rows.append(dict(group=f"D{g+1}", n=int(s.sum()), pred_mean=float(tau_hat[s].mean()),
                         obs_gate=est, se=se, ci_low=est - 1.96 * se, ci_high=est + 1.96 * se,
                         naive_diff=p1 - p0, rate_treated=p1, rate_control=p0))
    df = pd.DataFrame(rows)
    top, bot = df.iloc[-1], df.iloc[0]
    d = top.obs_gate - bot.obs_gate
    se_d = np.sqrt(top.se ** 2 + bot.se ** 2)
    # test omnibus d'égalité des 10 GATE (chi2 de Wald, groupes indépendants)
    wgt = 1 / df.se ** 2
    mean_w = np.sum(wgt * df.obs_gate) / np.sum(wgt)
    chi2 = float(np.sum(wgt * (df.obs_gate - mean_w) ** 2))
    tests = dict(d10_minus_d1=d, se=se_d, z=d / se_d, p_value_one_sided=stats.norm.sf(d / se_d),
                 chi2_equal_gates=chi2, p_value_equal_gates=float(stats.chi2.sf(chi2, q - 1)),
                 spearman_pred_obs=float(stats.spearmanr(df.pred_mean, df.obs_gate).statistic))
    return df, tests


def blp_calibration(tau_hat, phi):
    """Best Linear Predictor (Chernozhukov et al., 2018/2023), version pseudo-résultat DR :
    phi = a + b (tau_hat - mean(tau_hat)) + u.  b = 1 : CATE bien calibré ; b > 0 significatif :
    hétérogénéité détectée ; a ≈ ATE. Erreurs robustes HC1."""
    x = tau_hat - tau_hat.mean()
    res = sm.OLS(phi, sm.add_constant(x)).fit(cov_type="HC1")
    a, b = res.params
    sa, sb = res.bse
    return dict(alpha_ate=a, se_alpha=sa, beta_het=b, se_beta=sb,
                p_beta_gt0=float(stats.norm.sf(b / sb)), p_beta_eq1=float(2 * stats.norm.sf(abs(b - 1) / sb)))


def calibration_bins(tau_hat, phi, q=10):
    ranks = quantile_labels(tau_hat, q)
    rows = []
    for g in range(q):
        s = ranks == g
        rows.append(dict(group=g + 1, pred=float(tau_hat[s].mean()), dr_obs=float(phi[s].mean()),
                         se=float(phi[s].std() / np.sqrt(s.sum()))))
    return pd.DataFrame(rows)


def toc_rate(tau_hat, phi, grid=GRID):
    """RATE / AUTOC (Yadlowsky et al.) : TOC(q) = moyenne des scores DR dans le top q - ATE."""
    o = rank_order(tau_hat)
    c = np.cumsum(phi[o]) / np.arange(1, len(phi) + 1)
    idx = np.clip((grid * len(phi)).astype(int) - 1, 0, len(phi) - 1)
    toc = c[idx] - phi.mean()
    return toc, float(np.mean(toc))


def holm(pvals: pd.Series) -> pd.Series:
    """Correction de Holm-Bonferroni (multiplicité des tests)."""
    p = pvals.values
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return pd.Series(adj, index=pvals.index)
