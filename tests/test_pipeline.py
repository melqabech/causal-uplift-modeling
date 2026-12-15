"""Tests rapides sur données synthétiques (effets connus)."""
import numpy as np
import pandas as pd

from src import ate as A
from src import data as D
from src import evaluation as E
from src import iv as IV
from src import learners as L
from src import policy as P
from src import validation as V
from src import config as C


def _df(n=200_000):
    return D.make_synthetic(n=n, seed=1)


def test_split_preserves_treatment_share():
    df = _df()
    s = D.split(df)
    shares = df.groupby(s)[C.TREATMENT].mean()
    assert shares.max() - shares.min() < 0.005
    assert abs((s == "test").mean() - C.SPLIT["test"]) < 0.01


def test_balance_randomised():
    smd = V.smd_table(_df())
    assert smd.abs_smd.max() < 0.05


def test_diff_in_means_ci_and_lin():
    df = _df()
    dm = A.diff_in_means(df.conversion.values.astype(float), df.treatment.values.astype(float))
    assert dm["ci_low"] < dm["ate"] < dm["ci_high"] and dm["ate"] > 0
    lin = A.lin_regression_adjustment(df, "conversion")
    assert abs(lin["ate"] - dm["ate"]) < 3 * dm["se"]


def test_random_ranking_has_zero_qini():
    df = _df()
    y, t = df.conversion.values.astype(float), df.treatment.values.astype(float)
    m = E.summary_metrics(np.argsort(np.random.default_rng(0).random(len(y))), y, t)
    assert abs(m["qini_norm"]) < 0.15


def test_tlearner_ranks_true_effect():
    df = _df(400_000)
    X, t, y = df[C.FEATURES].values, df.treatment.values.astype(float), df.conversion.values.astype(float)
    tl = L.TLearner("logit").fit(X[:300_000], t[:300_000], y[:300_000], X[300_000:], t[300_000:], y[300_000:])
    tau = tl.predict(X[300_000:])
    # la vraie hétérogénéité dépend de f2 > 0.5
    assert tau[X[300_000:, 2] > 0.5].mean() > tau[X[300_000:, 2] <= 0.5].mean()


def test_policy_treat_all_equals_ate():
    df = _df()
    y, t = df.conversion.values.astype(float), df.treatment.values.astype(float)
    e = t.mean()
    v_all, v_none = P.value_ipw(np.ones(len(y)), y, t, e), P.value_ipw(np.zeros(len(y)), y, t, e)
    assert abs((v_all - v_none) - A.diff_in_means(y, t)["ate"]) < 1e-9


def test_wald_iv_one_sided():
    df = _df()
    r = IV.wald_iv(df.conversion.values.astype(float), df.exposure.values.astype(float), df.treatment.values.astype(float))
    assert r["one_sided_noncompliance"] and r["first_stage_F"] > 100
    assert abs(r["late"] * r["itt_d"] - r["itt_y"]) < 1e-12


def test_holm_monotone():
    p = pd.Series([0.01, 0.04, 0.03])
    adj = E.holm(p)
    assert (adj >= p).all() and adj.max() <= 1
