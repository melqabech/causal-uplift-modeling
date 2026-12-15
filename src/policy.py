"""Phase 5 — Évaluation hors échantillon des politiques de ciblage (valeur IPW et doublement robuste)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def value_ipw(pi, y, t, e):
    return np.mean(y * (t * pi / e + (1 - t) * (1 - pi) / (1 - e)))


def value_dr(pi, y, t, e, mu0, mu1):
    g1 = mu1 + t * (y - mu1) / e
    g0 = mu0 + (1 - t) * (y - mu0) / (1 - e)
    return np.mean(pi * g1 + (1 - pi) * g0)


def top_fraction_policy(score, frac):
    pi = np.zeros(len(score))
    if frac > 0:
        from .evaluation import rank_order
        pi[rank_order(score)[: int(round(frac * len(score)))]] = 1
    return pi


def policy_table(scores: dict, y, t, e, mu0, mu1, fracs, n_boot=200, seed=0, scale=1_000_000):
    """Conversions incrémentales vs 'Treat None' pour 1 M d'utilisateurs, IC bootstrap (apparié)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    g1 = mu1 + t * (y - mu1) / e
    g0 = mu0 + (1 - t) * (y - mu0) / (1 - e)
    ipw1, ipw0 = y * t / e, y * (1 - t) / (1 - e)
    pols = [("Treat None", "-", 0.0, np.zeros(n)), ("Treat All", "-", 1.0, np.ones(n))]
    for name, s in scores.items():
        for f in fracs:
            pols.append((name, name, f, top_fraction_policy(s, f)))
    W = [rng.poisson(1.0, n).astype("float32") for _ in range(n_boot)]
    rows = []
    for name, score_name, f, pi in pols:
        dr_inc = pi * (g1 - g0)            # gain par individu vs Treat None (DR)
        ipw_inc = pi * (ipw1 - ipw0)
        b_dr = [np.sum(w * dr_inc) / np.sum(w) for w in W]
        b_ipw = [np.sum(w * ipw_inc) / np.sum(w) for w in W]
        rows.append(dict(policy=name, score=score_name, fraction=f, n_treated_share=float(pi.mean()),
                         value_ipw=float(value_ipw(pi, y, t, e)), value_dr=float(value_dr(pi, y, t, e, mu0, mu1)),
                         inc_conv_per_1M_dr=float(dr_inc.mean() * scale),
                         inc_lo_dr=float(np.quantile(b_dr, 0.025) * scale),
                         inc_hi_dr=float(np.quantile(b_dr, 0.975) * scale),
                         inc_conv_per_1M_ipw=float(ipw_inc.mean() * scale),
                         inc_lo_ipw=float(np.quantile(b_ipw, 0.025) * scale),
                         inc_hi_ipw=float(np.quantile(b_ipw, 0.975) * scale)))
    return pd.DataFrame(rows)


def profit_scenarios(policy_df: pd.DataFrame, costs, values, scale=1_000_000):
    """Simulation de scénarios économiques (hypothèses illustratives, PAS un ROI réel)."""
    rows = []
    for c in costs:
        for v in values:
            d = policy_df.copy()
            d["profit"] = v * d["inc_conv_per_1M_dr"] - c * d["n_treated_share"] * scale
            best = d.loc[d["profit"].idxmax()]
            all_ = d[d.policy == "Treat All"].iloc[0]
            rows.append(dict(cost_per_treated=c, value_per_conversion=v, best_policy=best.policy,
                             best_score=best.score, best_fraction=best.fraction, best_profit=best.profit,
                             treat_all_profit=all_.profit,
                             break_even_cost_per_conv=c / max(1e-12, all_.inc_conv_per_1M_dr / scale)))
    return pd.DataFrame(rows)
