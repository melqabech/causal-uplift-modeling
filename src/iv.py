"""Extension — Variables instrumentales : treatment comme instrument de exposure (LATE / CACE)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def wald_iv(y, d, z, w=None) -> dict:
    """Estimateur de Wald = ITT_Y / ITT_D, IC par méthode delta (covariance des deux ITT).
    Avec non-respect unilatéral (aucun exposé chez les témoins), LATE = effet sur les exposés (Bloom)."""
    z1, z0 = z == 1, z == 0
    if w is None:
        w = np.ones(len(y))
    def wm(a, m):
        return np.sum(w[m] * a[m]) / np.sum(w[m])
    itt_y = wm(y, z1) - wm(y, z0)
    itt_d = wm(d, z1) - wm(d, z0)
    late = itt_y / itt_d
    # Var/Cov de (ITT_Y, ITT_D) par linéarisation (poids de Hájek ; poids unitaires = cas classique)
    def vc(m):
        ww = w[m] / np.sum(w[m])
        ry, rd = y[m] - wm(y, m), d[m] - wm(d, m)
        return np.array([[np.sum(ww**2 * ry * ry), np.sum(ww**2 * ry * rd)],
                         [np.sum(ww**2 * ry * rd), np.sum(ww**2 * rd * rd)]])
    V = vc(z1) + vc(z0)
    g = np.array([1 / itt_d, -itt_y / itt_d ** 2])
    se = float(np.sqrt(g @ V @ g))
    se_d = float(np.sqrt(V[1, 1]))
    return dict(itt_y=float(itt_y), itt_d=float(itt_d), se_itt_y=float(np.sqrt(V[0, 0])), first_stage_F=float((itt_d / se_d) ** 2),
                compliance_control=float(d[z0].mean()), compliance_treated=float(d[z1].mean()),
                late=float(late), se=se, ci_low=float(late - 1.96 * se), ci_high=float(late + 1.96 * se),
                one_sided_noncompliance=bool(d[z0].sum() == 0),
                naive_exposed_vs_unexposed=float(y[d == 1].mean() - y[d == 0].mean()),
                p_value=float(2 * stats.norm.sf(abs(late / se))))
