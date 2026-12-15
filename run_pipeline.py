"""Pipeline complet : Causal Uplift Modeling sur Criteo Uplift v2.1 (version corrigée).

Usage :
    python run_pipeline.py                 # données réelles (data/raw/criteo-research-uplift-v2.1.csv.gz)
    python run_pipeline.py --synthetic     # jeu SYNTHÉTIQUE au même schéma (test du code uniquement)
    python run_pipeline.py --stages validation,ate     # étapes choisies (les autres sont relues du cache)

Étapes : data -> validation -> ate -> models -> evaluation -> interpret -> stability -> policy -> iv -> visit
Le test (30 %) n'est utilisé que pour l'évaluation finale ; tout choix (hyperparamètres, modèle retenu)
est fait sur la validation (20 %).
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import ate as A
from src import config as C
from src import data as D
from src import evaluation as E
from src import interpret as I
from src import iv as IV
from src import learners as L
from src import policy as P
from src import validation as V
from src.plots import GREY, PALETTE, plt, save, setup

warnings.filterwarnings("ignore")
setup()
for d in (C.DATA_PROCESSED, C.MODELS, C.FIGURES, C.TABLES):
    d.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = C.REPORTS / "results.json"
PARQUET = C.DATA_PROCESSED / "criteo_v21.parquet"
PRED_DIR = C.DATA_PROCESSED / "predictions"
PROP_FILE = C.DATA_PROCESSED / "propensity_e_hat.npy"
PRED_DIR.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def load_results():
    return json.loads(RESULTS_FILE.read_text()) if RESULTS_FILE.exists() else {}


def save_results(res):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    RESULTS_FILE.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=conv))


def tab(df, name):
    df.to_csv(C.TABLES / f"{name}.csv", index=False)
    return df


# ============================================================================ données
def get_data(synthetic: bool):
    global PARQUET
    if synthetic:
        PARQUET = C.DATA_PROCESSED / "synthetic.parquet"
    if PARQUET.exists():
        return pd.read_parquet(PARQUET)
    if synthetic:
        df = D.make_synthetic()
    else:
        if not C.RAW_FILE.exists():
            raise FileNotFoundError(f"Placez le fichier Criteo v2.1 dans {C.RAW_FILE}")
        df = D.load_criteo()
    df["split"] = D.split(df).astype("category")
    df.to_parquet(PARQUET, index=False)
    return df


def arrays(df, part, outcome):
    s = df[df["split"] == part]
    return (s[C.FEATURES].to_numpy("float32"), s[C.TREATMENT].to_numpy("int8").astype(float),
            s[outcome].to_numpy("int8").astype(float))


def e_of(df, part):
    """Propension estimée e(x) : hors-fold pour le train, modèle ajusté sur le train pour valid / test."""
    e_all = np.load(PROP_FILE)
    return e_all[(df["split"] == part).to_numpy()]


# ============================================================================ 1. données & dictionnaire
def stage_data(df, res):
    rep = D.integrity_report(df)
    rep["split_sizes"] = df["split"].value_counts().to_dict()
    rep["split_balance"] = (df.groupby("split", observed=True)[[C.TREATMENT, "conversion", "visit", C.EXPOSURE]]
                            .mean().round(6).to_dict(orient="index"))
    res["data"] = rep
    desc = df[C.FEATURES].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    desc["n_unique"] = [rep["n_unique_per_feature"][f] for f in C.FEATURES]
    tab(desc.reset_index().rename(columns={"index": "variable"}), "data_descriptive_stats")
    dico = pd.DataFrame([
        *[dict(variable=f, type="continue (float)", role="caractéristique anonymisée (pré-traitement)",
               utilisation="variable explicative X", interpretation="non interprétable économiquement")
          for f in C.FEATURES],
        dict(variable="treatment", type="binaire", role="affectation randomisée au groupe traité",
             utilisation="traitement principal T (analyse ITT)", interpretation="1 = éligible à la publicité"),
        dict(variable="exposure", type="binaire", role="exposition effective (post-affectation, dépend de l'enchère)",
             utilisation="extension VI uniquement (jamais une variable explicative)", interpretation="1 = publicité affichée"),
        dict(variable="visit", type="binaire", role="résultat secondaire", utilisation="Y secondaire",
             interpretation="1 = visite du site de l'annonceur"),
        dict(variable="conversion", type="binaire", role="résultat principal", utilisation="Y principal",
             interpretation="1 = conversion"),
    ])
    tab(dico, "data_dictionary")
    log(f"données : {rep['n_rows']:,} lignes, T={rep['treatment_share']:.3f}, conv={rep['conversion_rate']:.5f}")


# ============================================================================ 2. validation expérimentale
def stage_validation(df, res):
    smd = tab(V.smd_table(df), "balance_smd_ks")
    tab(V.quantile_table(df), "balance_quantiles")
    post = tab(V.post_randomisation_checks(df), "post_randomisation_checks")
    expo = tab(V.exposure_profile(df), "exposure_profile_smd")
    pdiag = V.propensity_diagnostic(df)
    # SMD par partition (la stratification préserve-t-elle l'équilibre ?)
    rows = []
    for part in ("train", "valid", "test"):
        s = V.smd_table(df[df["split"] == part])
        rows.append(dict(split=part, max_abs_smd=float(s.abs_smd.max()), treatment_share=float(
            df.loc[df["split"] == part, C.TREATMENT].mean())))
    tab(pd.DataFrame(rows), "balance_by_split")

    res["validation"] = dict(
        max_abs_smd=float(smd.abs_smd.max()), n_smd_gt_0_1=int((smd.abs_smd > 0.1).sum()),
        n_smd_gt_0_05=int((smd.abs_smd > 0.05).sum()), max_ks=float(smd.ks_stat.max()),
        variance_ratio_range=[float(smd.variance_ratio.min()), float(smd.variance_ratio.max())],
        propensity={k: v for k, v in pdiag.items() if not k.startswith(("p_hat_l", "t_test"))},
        exposure_rate_treated=float(post.loc[post.group == "traité", "exposure_rate"].iloc[0]),
        exposure_rate_control=float(post.loc[post.group == "témoin", "exposure_rate"].iloc[0]),
        max_abs_smd_exposed_vs_not=float(expo.smd_exposed_vs_not.abs().max()),
    )
    # --- figures
    fig, ax = plt.subplots(figsize=(6, 4.2))
    s = smd.sort_values("smd")
    ax.axvspan(-0.1, 0.1, color="#eef4fc", zorder=0, label="|SMD| < 0,1")
    ax.axvline(0, color=GREY, lw=0.8)
    ax.scatter(s.smd, s.variable, color=PALETTE[0], s=40, zorder=3, label="Traité vs témoin")
    ax.scatter(expo.set_index("variable").loc[s.variable, "smd_exposed_vs_not"], s.variable, marker="D",
               color=PALETTE[1], s=30, zorder=3, label="Exposés vs non exposés (traités)")
    ax.set_xlabel("Différence moyenne standardisée (SMD)")
    ax.set_title("Love plot : équilibre des covariables")
    ax.legend(loc="lower right")
    save(fig, C.FIGURES / "01_love_plot.png")

    samp = df.sample(n=min(1_000_000, len(df)), random_state=C.SEED)
    fig, axes = plt.subplots(3, 4, figsize=(12, 7.5))
    for ax, f in zip(axes.ravel(), C.FEATURES):
        lo, hi = np.quantile(samp[f], [0.005, 0.995])
        bins = np.linspace(lo, hi, 40) if hi > lo else 20
        for tval, col, lab in ((0, PALETTE[1], "Témoin"), (1, PALETTE[0], "Traité")):
            ax.hist(samp.loc[samp[C.TREATMENT] == tval, f], bins=bins, density=True, histtype="step",
                    lw=1.6, color=col, label=lab)
        ks = smd.set_index("variable").loc[f, "ks_stat"]
        ax.set_title(f"{f}  (KS = {ks:.3f})", fontsize=9)
        ax.tick_params(labelsize=7)
    axes[0, 0].legend()
    fig.suptitle("Distributions des covariables par groupe (densités, 1 M lignes, 0,5-99,5 %)")
    fig.tight_layout()
    save(fig, C.FIGURES / "02_distributions_by_group.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, title in ((axes[0], "p_hat_logistic", "Logistique"), (axes[1], "p_hat_lightgbm", "LightGBM")):
        ph, tt = pdiag[key], pdiag["t_test"]
        bins = np.linspace(np.quantile(ph, 0.001), np.quantile(ph, 0.999), 60)
        for tval, col, lab in ((0, PALETTE[1], "Témoin"), (1, PALETTE[0], "Traité")):
            ax.hist(ph[tt == tval], bins=bins, density=True, histtype="step", lw=1.6, color=col, label=lab)
        auc = pdiag["auc_logistic" if key.endswith("logistic") else "auc_lightgbm"]
        ax.set_title(f"P(T=1 | X) — {title} (AUC test = {auc:.3f})")
        ax.set_xlabel("Probabilité d'affectation prédite")
    axes[0].legend()
    save(fig, C.FIGURES / "03_propensity_diagnostic.png")
    log(f"validation : max|SMD|={smd.abs_smd.max():.4f}, AUC P(T|X) LR={pdiag['auc_logistic']:.3f} "
        f"LGBM={pdiag['auc_lightgbm']:.3f}")


# ============================================================================ 2b. propension e(x)
def stage_propensity(df, res):
    """Criteo agrège plusieurs tests aux ratios d'affectation différents : e(x) est estimé (cross-fitting
    2 plis sur le train, modèle complet du train pour valid / test) et utilisé dans IPW / AIPW / DR."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    X = df[C.FEATURES].to_numpy("float32")
    t = df[C.TREATMENT].to_numpy("int8")
    sp = df["split"].to_numpy()
    e_all = np.zeros(len(df))
    tr = np.flatnonzero(sp == "train")
    for a, b in StratifiedKFold(2, shuffle=True, random_state=C.SEED).split(tr, t[tr]):
        e_all[tr[b]] = L.Propensity().fit(X[tr[a]], t[tr[a]]).predict(X[tr[b]])
    prop = L.Propensity().fit(X[tr], t[tr])
    other = np.flatnonzero(sp != "train")
    e_all[other] = prop.predict(X[other])
    np.save(PROP_FILE, e_all)
    joblib.dump(prop, C.MODELS / "propensity.joblib", compress=3)
    te = sp == "test"
    dec = pd.qcut(e_all[te], 10, labels=False, duplicates="drop")
    cal = (pd.DataFrame({"e_hat": e_all[te], "t": t[te], "visit": df["visit"].to_numpy()[te],
                         "conversion": df["conversion"].to_numpy()[te], "dec": dec})
           .groupby("dec").agg(e_hat_mean=("e_hat", "mean"), treatment_share=("t", "mean"),
                               visit_rate=("visit", "mean"), conversion_rate=("conversion", "mean"), n=("t", "size"))
           .reset_index())
    tab(cal, "propensity_calibration_test")
    res["propensity"] = dict(auc_test=float(roc_auc_score(t[te], e_all[te])),
                             quantiles={q: float(np.quantile(e_all, q)) for q in (0.001, 0.01, 0.5, 0.99, 0.999)},
                             calibration=cal.to_dict(orient="records"))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax2 = ax
    x = cal.dec + 1
    ax2.bar(x - 0.2, cal.visit_rate * 100, width=0.4, color=PALETTE[0], label="Taux de visite (%)")
    ax2.bar(x + 0.2, cal.conversion_rate * 1000, width=0.4, color=PALETTE[1], label="Taux de conversion (‰)")
    for xi, (eh, ts) in enumerate(zip(cal.e_hat_mean, cal.treatment_share)):
        ax2.annotate(f"e={eh:.3f}\nT={ts:.3f}", (xi + 1, 0), xytext=(0, -26), textcoords="offset points",
                     ha="center", fontsize=6.5, color="#555555")
    ax2.set_xticks(x, [f"D{i}" for i in x])
    ax2.set_title("Déciles de propension estimée e(x) (test) : ratio d'affectation et niveaux de résultats")
    ax2.legend()
    fig.subplots_adjust(bottom=0.22)
    save(fig, C.FIGURES / "03b_propensity_deciles.png")
    log(f"propension : AUC test = {res['propensity']['auc_test']:.4f}")


# ============================================================================ 3. ITT / ATE
def stage_ate(df, res):
    out = {}
    rows = []
    rng = np.random.default_rng(C.SEED)
    sub = df.iloc[rng.choice(len(df), min(C.N_LOGIT_INFERENCE, len(df)), replace=False)]
    for oc in C.OUTCOMES:
        dm = A.diff_in_means(df[oc].to_numpy(float), df[C.TREATMENT].to_numpy(float))
        l0, l1 = A.logit_ate(sub, oc, adjusted=False), A.logit_ate(sub, oc, adjusted=True)
        lin = A.lin_regression_adjustment(sub, oc)
        e_all = np.load(PROP_FILE)
        yy, tt = df[oc].to_numpy(float), df[C.TREATMENT].to_numpy(float)
        ipw = A.ipw_hajek(yy, tt, e_all)
        strat = A.post_stratified(yy, tt, e_all)
        dm_sub = A.diff_in_means(sub[oc].to_numpy(float), sub[C.TREATMENT].to_numpy(float))
        by_split = {p: A.diff_in_means(df.loc[df.split == p, oc].to_numpy(float),
                                       df.loc[df.split == p, C.TREATMENT].to_numpy(float))["ate"]
                    for p in ("train", "valid", "test")}
        out[oc] = dict(diff_in_means=dm, logit_simple=l0, logit_adjusted=l1, lin=lin, ipw_hajek=ipw,
                       post_stratified=strat,
                       diff_in_means_subsample=dm_sub, ate_by_split=by_split)
        rows += [
            dict(outcome=oc, estimator="Différence de moyennes (échantillon complet)", n=len(df),
                 estimate=dm["ate"], ci_low=dm["ci_low"], ci_high=dm["ci_high"], se=dm["se"]),
            dict(outcome=oc, estimator="Différence de moyennes (sous-échantillon)", n=len(sub),
                 estimate=dm_sub["ate"], ci_low=dm_sub["ci_low"], ci_high=dm_sub["ci_high"], se=dm_sub["se"]),
            dict(outcome=oc, estimator="Logit T seul -> différence de risques", n=len(sub),
                 estimate=l0["risk_difference"], ci_low=l0["ci_low"], ci_high=l0["ci_high"], se=l0["se_rd"]),
            dict(outcome=oc, estimator="Logit T + X -> différence de risques moyenne", n=len(sub),
                 estimate=l1["risk_difference"], ci_low=l1["ci_low"], ci_high=l1["ci_high"], se=l1["se_rd"]),
            dict(outcome=oc, estimator="Lin : MCO T + X + T×X (HC1)", n=len(sub),
                 estimate=lin["ate"], ci_low=lin["ci_low"], ci_high=lin["ci_high"], se=lin["se"]),
            dict(outcome=oc, estimator="IPW Hájek, e(x) estimé (échantillon complet)", n=len(df),
                 estimate=ipw["ate"], ci_low=ipw["ci_low"], ci_high=ipw["ci_high"], se=ipw["se"]),
            dict(outcome=oc, estimator="Post-stratification sur 20 quantiles de e(x)", n=len(df),
                 estimate=strat["ate"], ci_low=strat["ci_low"], ci_high=strat["ci_high"], se=strat["se"]),
        ]
        log(f"ITT {oc}: {dm['ate']:.6f} [{dm['ci_low']:.6f}; {dm['ci_high']:.6f}] lift={dm['relative_lift']:.1%}")
    t = tab(pd.DataFrame(rows), "ate_benchmark")
    res["ate"] = out

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, oc in zip(axes, C.OUTCOMES):
        d = t[t.outcome == oc].iloc[::-1]
        scale = 100
        ax.errorbar(d.estimate * scale, range(len(d)), xerr=[(d.estimate - d.ci_low) * scale,
                    (d.ci_high - d.estimate) * scale], fmt="o", color=PALETTE[0], ecolor=PALETTE[0],
                    capsize=3, ms=6, lw=1.5)
        ax.set_yticks(range(len(d)), d.estimator, fontsize=8)
        ax.set_xlabel("Effet ITT (points de pourcentage)")
        ax.set_title(f"{oc} : estimateurs de l'effet moyen (IC 95 %)")
    fig.tight_layout()
    save(fig, C.FIGURES / "04_itt_estimators.png")


# ============================================================================ 4. modèles de CATE
def tune_nuisance(Xtr, ttr, ytr, Xv, tv, yv):
    import optuna
    from sklearn.metrics import log_loss
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rng = np.random.default_rng(C.SEED)
    i = rng.choice(len(ytr), min(C.N_OPTUNA_SUBSAMPLE, len(ytr)), replace=False)
    j = rng.choice(len(yv), min(1_000_000, len(yv)), replace=False)
    A_, B_ = np.column_stack([Xtr[i], ttr[i]]), np.column_stack([Xv[j], tv[j]])

    def obj(trial):
        params = dict(num_leaves=trial.suggest_int("num_leaves", 7, 63, log=True),
                      min_child_samples=trial.suggest_int("min_child_samples", 200, 10000, log=True),
                      learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                      reg_lambda=trial.suggest_float("reg_lambda", 0.1, 100, log=True),
                      colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0))
        m = L.fit_clf(L.lgbm_clf(params), A_, ytr[i], B_, yv[j])
        return log_loss(yv[j], L.p1(m, B_))

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    st.optimize(obj, n_trials=C.OPTUNA_TRIALS)
    return st.best_params, st.trials_dataframe()


def tune_final_stage(Xtr, phi_tr, Xv, phi_v):
    """Optuna sur l'étape finale du DR-Learner : minimise la perte DR (MSE du pseudo-résultat) en validation."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rng = np.random.default_rng(C.SEED + 1)
    i = rng.choice(len(phi_tr), min(C.N_OPTUNA_SUBSAMPLE, len(phi_tr)), replace=False)

    def obj(trial):
        params = dict(num_leaves=trial.suggest_int("num_leaves", 3, 31, log=True),
                      min_child_samples=trial.suggest_int("min_child_samples", 1000, 50000, log=True),
                      learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                      reg_lambda=trial.suggest_float("reg_lambda", 1, 1000, log=True))
        m = L.fit_reg(L.lgbm_reg(params), Xtr[i], phi_tr[i], Xv, phi_v)
        return float(np.mean((phi_v - m.predict(Xv)) ** 2))

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    st.optimize(obj, n_trials=C.OPTUNA_TRIALS)
    return st.best_params, st.trials_dataframe()


def stage_models(df, res, outcome=C.MAIN_OUTCOME, tune=True, with_cf=True):
    Xtr, ttr, ytr = arrays(df, "train", outcome)
    Xv, tv, yv = arrays(df, "valid", outcome)
    Xte, tte, yte = arrays(df, "test", outcome)
    prop = joblib.load(C.MODELS / "propensity.joblib")
    ev = prop.predict(Xv)
    info = dict(e_train=float(ttr.mean()))
    params_nuis, params_final = None, None
    cached = C.TABLES / f"optuna_nuisance_{outcome}.csv"
    if tune and cached.exists():                       # reprise : réutilise l'étude Optuna déjà menée
        tr_ = pd.read_csv(cached).sort_values("value").iloc[0]
        params_nuis = {k.replace("params_", ""): (int(v) if k in ("params_num_leaves", "params_min_child_samples")
                                                   else float(v)) for k, v in tr_.items() if k.startswith("params_")}
        info["optuna_nuisance_best"] = params_nuis
    elif tune:
        params_nuis, trials = tune_nuisance(Xtr, ttr, ytr, Xv, tv, yv)
        tab(trials, f"optuna_nuisance_{outcome}")
        info["optuna_nuisance_best"] = params_nuis
        log(f"Optuna nuisance : {params_nuis}")

    models, timings = {}, {}

    def run(key, model, **kw):
        t0 = time.time()
        model.fit(Xtr, ttr, ytr, Xv, tv, yv, **kw)
        timings[key] = time.time() - t0
        models[key] = model
        log(f"  {key} ajusté en {timings[key]:.0f}s")
        return model

    # Modèle 1 : logit avec interactions (statsmodels, sous-échantillon pour l'inférence)
    rng = np.random.default_rng(C.SEED)
    i = rng.choice(len(ytr), min(C.N_LOGIT_INFERENCE, len(ytr)), replace=False)
    t0 = time.time()
    il = L.InteractionLogit().fit(Xtr[i], ttr[i], ytr[i])
    timings["Logit interactions"], models["Logit interactions"] = time.time() - t0, il
    itab, wald = il.interaction_table()
    tab(itab, f"interaction_logit_{outcome}")
    info["interaction_wald"] = wald

    # Régularisation de la logistique (T-Learner) choisie en validation
    from sklearn.metrics import log_loss
    grid = []
    for creg in (0.001, 0.01, 0.1, 1.0):
        m0 = L.logistic(creg).fit(Xtr[ttr == 0], ytr[ttr == 0])
        grid.append(dict(C=creg, logloss_valid_control=log_loss(yv[tv == 0], L.p1(m0, Xv[tv == 0]))))
    grid = tab(pd.DataFrame(grid), f"logistic_regularization_{outcome}")
    best_c = float(grid.loc[grid.logloss_valid_control.idxmin(), "C"])
    info["logistic_best_C"] = best_c

    run("S-Learner LGBM", L.SLearner(params_nuis))
    run("T-Learner Logistique", L.TLearner("logit", C_reg=best_c))
    tl = run("T-Learner LGBM", L.TLearner("lgbm", params_nuis, params_nuis))
    run("X-Learner LGBM", L.XLearner(tl, prop))

    t0 = time.time()
    nuis = L.crossfit_nuisance(Xtr, ttr, ytr, params=params_nuis)
    mu0v, mu1v = tl.predict_mu(Xv)
    m_v = ev * mu1v + (1 - ev) * mu0v
    nuis_v = (mu0v, mu1v, m_v, ev)
    timings["cross-fitting nuisances"] = time.time() - t0
    log(f"  cross-fitting en {timings['cross-fitting nuisances']:.0f}s")
    if tune:
        phi_tr = L.dr_pseudo_outcome(ytr, ttr, nuis[0], nuis[1], nuis[3])
        phi_v = L.dr_pseudo_outcome(yv, tv, mu0v, mu1v, ev)
        params_final, trials = tune_final_stage(Xtr, phi_tr, Xv, phi_v)
        tab(trials, f"optuna_dr_final_{outcome}")
        info["optuna_final_best"] = params_final
        log(f"Optuna étape finale DR : {params_final}")
    run("R-Learner LGBM", L.RLearner(params_final), nuis=nuis, nuis_v=nuis_v)
    run("DR-Learner LGBM", L.DRLearner(params_final), nuis=nuis, nuis_v=nuis_v)
    if with_cf:
        j = rng.choice(len(ytr), min(C.N_CAUSAL_FOREST, len(ytr)), replace=False)
        t0 = time.time()
        cf = L.CausalForest().fit(Xtr[j], ttr[j], ytr[j])
        timings["Causal Forest"], models["Causal Forest"] = time.time() - t0, cf
        log(f"  Causal Forest ajustée en {timings['Causal Forest']:.0f}s")
        info["cf_importance"] = dict(zip(C.FEATURES, map(float, cf.feature_importances_)))

    preds = {"valid": {}, "test": {}}
    for k, m in models.items():
        preds["valid"][k] = m.predict(Xv).astype("float64")
        preds["test"][k] = m.predict(Xte).astype("float64")
    mu0t, mu1t = tl.predict_mu(Xte)
    np.savez_compressed(PRED_DIR / f"{outcome}.npz",
                        **{f"valid__{k}": v for k, v in preds["valid"].items()},
                        **{f"test__{k}": v for k, v in preds["test"].items()},
                        mu0_test=mu0t, mu1_test=mu1t, mu0_valid=mu0v, mu1_valid=mu1v)
    joblib.dump({k: m for k, m in models.items() if k not in ("X-Learner LGBM", "Causal Forest")},
                C.MODELS / f"cate_models_{outcome}.joblib", compress=3)
    info["timings_s"] = timings
    info["nuisance_quality"] = dict(
        logloss_mu0_valid=float(log_loss(yv[tv == 0], mu0v[tv == 0])),
        logloss_mu1_valid=float(log_loss(yv[tv == 1], mu1v[tv == 1])))
    res.setdefault("models", {})[outcome] = info


def load_preds(outcome):
    z = np.load(PRED_DIR / f"{outcome}.npz")
    out = {"valid": {}, "test": {}}
    extra = {}
    for k in z.files:
        if "__" in k:
            part, name = k.split("__", 1)
            out[part][name] = z[k]
        else:
            extra[k] = z[k]
    return out, extra


# ============================================================================ 5. évaluation
def stage_evaluation(df, res, outcome=C.MAIN_OUTCOME, n_boot=C.N_BOOT, figs=True):
    preds, ex = load_preds(outcome)
    _, tv, yv = arrays(df, "valid", outcome)
    _, tte, yte = arrays(df, "test", outcome)
    ev, ete = e_of(df, "valid"), e_of(df, "test")
    wv, wte = E.ipw_weights(tv, ev), E.ipw_weights(tte, ete)

    # Sélection sur la validation (courbes pondérées par 1/e(x))
    val = tab(E.metrics_table(preds["valid"], yv, tv, w0=wv), f"uplift_metrics_valid_{outcome}")
    best = val.loc[val.qini_norm.idxmax(), "model"]
    # Test : métriques + bootstrap apparié
    boot = E.bootstrap_metrics(preds["test"], yte, tte, n_boot=n_boot, w0=wte)
    test = E.metrics_table(preds["test"], yte, tte, boot, w0=wte)
    unw = E.metrics_table(preds["test"], yte, tte)[["model", "qini_norm", "uplift@10"]]
    test = tab(test.merge(unw.add_suffix("_unweighted").rename(columns={"model_unweighted": "model"}), on="model"),
               f"uplift_metrics_test_{outcome}")
    diffs = tab(E.paired_difference(boot, best), f"uplift_paired_diff_{outcome}")
    rnd = np.random.default_rng(1).random(len(yte))
    rnd_m = E.summary_metrics(E.rank_order(rnd), yte, tte, wte)

    # GATE, BLP, calibration, RATE (score AIPW avec e(x) estimé)
    phi = L.dr_pseudo_outcome(yte, tte, ex["mu0_test"], ex["mu1_test"], ete)
    gates, blp, toc = {}, [], {}
    for k, v in preds["test"].items():
        g, tests = E.gate_by_quantile(v, yte, tte, phi)
        g.insert(0, "model", k)
        gates[k] = (g, tests)
        b = E.blp_calibration(v, phi)
        tc, autoc = E.toc_rate(v, phi)
        toc[k] = tc
        blp.append(dict(model=k, **b, autoc=autoc, **{f"gate_{kk}": vv for kk, vv in tests.items()}))
    blp = pd.DataFrame(blp)
    blp["p_beta_gt0_holm"] = E.holm(blp.p_beta_gt0).values
    blp["p_d10_d1_holm"] = E.holm(blp.gate_p_value_one_sided).values
    tab(blp, f"cate_heterogeneity_tests_{outcome}")
    tab(pd.concat([g for g, _ in gates.values()]), f"gate_deciles_{outcome}")
    tab(E.calibration_bins(preds["test"][best], phi).assign(model=best), f"cate_calibration_{outcome}")
    # Bootstrap du GATE D10 - D1 (modèle retenu)
    rng = np.random.default_rng(7)
    v = preds["test"][best]
    ranks = E.quantile_labels(v, 10)
    bd = []
    for _ in range(n_boot):
        w = rng.poisson(1.0, len(yte))
        gg = [np.sum(w[ranks == g] * phi[ranks == g]) / np.sum(w[ranks == g]) for g in (0, 9)]
        bd.append(gg[1] - gg[0])
    # Corrélation des classements entre modèles
    corr = pd.DataFrame(preds["test"]).corr(method="spearman")
    corr.round(3).reset_index().to_csv(C.TABLES / f"cate_rank_correlation_{outcome}.csv", index=False)
    dist = pd.DataFrame({k: pd.Series(v).describe(percentiles=[0.01, 0.1, 0.5, 0.9, 0.99])
                         for k, v in preds["test"].items()}).T
    dist["share_negative"] = [float((v < 0).mean()) for v in preds["test"].values()]
    tab(dist.reset_index().rename(columns={"index": "model"}), f"cate_distribution_{outcome}")

    res.setdefault("evaluation", {})[outcome] = dict(
        selected_on_valid=best, valid=val.to_dict(orient="records"), test=test.to_dict(orient="records"),
        random_test=rnd_m, paired_diff=diffs.to_dict(orient="records"),
        heterogeneity=blp.to_dict(orient="records"),
        gate_best=gates[best][0].to_dict(orient="records"), gate_best_tests=gates[best][1],
        d10_d1_bootstrap_ci=[float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
        ate_dr_test=float(phi.mean()), ate_dr_se=float(phi.std() / np.sqrt(len(phi))),
    )
    log(f"[{outcome}] modèle retenu sur validation : {best}")
    if not figs:
        return
    sfx = "" if outcome == C.MAIN_OUTCOME else f"_{outcome}"
    order_names = list(preds["test"].keys())
    colors = {k: PALETTE[i % len(PALETTE)] for i, k in enumerate(order_names)}

    # Courbes Qini et Uplift (test) — courbes complètes pour 4 modèles clés + aléatoire
    key_models = [m for m in ["Logit interactions", "T-Learner LGBM", "X-Learner LGBM", "DR-Learner LGBM",
                              "Causal Forest", best] if m in preds["test"]]
    key_models = list(dict.fromkeys(key_models))[:5]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, kind in zip(axes, ("qini", "uplift")):
        for k in key_models:
            q, u = E.curves(E.rank_order(preds["test"][k]), yte, tte, wte)
            ax.plot(E.GRID * 100, q if kind == "qini" else u, color=colors[k], lw=1.8, label=k)
        q, u = E.curves(E.rank_order(rnd), yte, tte, wte)
        end = (q if kind == "qini" else u)[-1]
        ax.plot([0, 100], [0, end], color=GREY, lw=1.2, ls="--", label="Ciblage aléatoire")
        ax.set_xlabel("Population ciblée (%)")
        ax.set_ylabel("Conversions incrémentales cumulées" if kind == "qini" else "Uplift cumulé × effectif")
        ax.set_title(("Courbe de Qini" if kind == "qini" else "Courbe d'uplift") + f" — test ({outcome})")
    axes[0].legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, C.FIGURES / f"05_qini_uplift_curves{sfx}.png")

    # Métriques avec IC
    fig, ax = plt.subplots(figsize=(7, 4))
    t2 = test.sort_values("qini_norm")
    ax.errorbar(t2.qini_norm, range(len(t2)), xerr=[t2.qini_norm - t2.qini_norm_lo, t2.qini_norm_hi - t2.qini_norm],
                fmt="o", color=PALETTE[0], capsize=3, lw=1.5)
    ax.axvline(0, color=GREY, lw=1, ls="--")
    ax.set_yticks(range(len(t2)), t2.model)
    ax.set_xlabel("Qini normalisé (0 = aléatoire), IC bootstrap 95 %")
    ax.set_title(f"Qualité du classement uplift — test ({outcome})")
    save(fig, C.FIGURES / f"06_qini_ci{sfx}.png")

    # GATE par décile (4 modèles)
    show = key_models[:4]
    fig, axes = plt.subplots(1, len(show), figsize=(3.3 * len(show), 3.6), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), show):
        g = gates[k][0]
        x = np.arange(1, 11)
        ax.bar(x, g.obs_gate * 100, color=PALETTE[0], width=0.7, label="GATE observé (exp.)")
        ax.errorbar(x, g.obs_gate * 100, yerr=1.96 * g.se * 100, fmt="none", ecolor="#1f4f8f", lw=1, capsize=2)
        ax.plot(x, g.pred_mean * 100, "o-", color=PALETTE[1], ms=4, lw=1.5, label="CATE prédit moyen")
        ax.axhline(phi.mean() * 100, color=GREY, ls="--", lw=1, label="ATE (AIPW)")
        ax.set_title(k, fontsize=9)
        ax.set_xticks(x, [f"D{i}" for i in x], fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel("Effet (points de %)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle(f"GATE par décile de CATE prédit — test ({outcome})")
    fig.tight_layout()
    save(fig, C.FIGURES / f"07_gate_deciles{sfx}.png")

    # Calibration du CATE (modèle retenu) + TOC
    cal = E.calibration_bins(preds["test"][best], phi)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    ax.errorbar(cal.pred * 100, cal.dr_obs * 100, yerr=1.96 * cal.se * 100, fmt="o", color=PALETTE[0], capsize=3)
    lim = [min(cal.pred.min(), cal.dr_obs.min()) * 100, max(cal.pred.max(), cal.dr_obs.max()) * 100]
    ax.plot(lim, lim, color=GREY, ls="--", lw=1, label="Calibration parfaite")
    b = blp.set_index("model").loc[best]
    ax.set_title(f"Calibration du CATE — {best}\nBLP : pente = {b.beta_het:.2f} (SE {b.se_beta:.2f})", fontsize=9.5)
    ax.set_xlabel("CATE prédit moyen (points de %)")
    ax.set_ylabel("Effet DR observé (points de %)")
    ax.legend()
    ax = axes[1]
    for k in key_models:
        ax.plot(E.GRID * 100, toc[k] * 100, color=colors[k], lw=1.6, label=k)
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xlabel("Top q % ciblé")
    ax.set_ylabel("TOC(q) = effet top q − ATE (pts %)")
    ax.set_title("Courbe TOC (RATE / AUTOC)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, C.FIGURES / f"08_cate_calibration_toc{sfx}.png")

    # Distribution des CATE
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k in key_models:
        v = preds["test"][k] * 100
        lo, hi = np.quantile(v, [0.005, 0.995])
        ax.hist(np.clip(v, lo, hi), bins=80, histtype="step", density=True, lw=1.5, color=colors[k], label=k)
    ax.axvline(res["ate"][outcome]["diff_in_means"]["ate"] * 100, color=GREY, ls="--", lw=1, label="ITT")
    ax.set_xlabel("CATE prédit (points de %)")
    ax.set_title(f"Distribution des CATE prédits — test ({outcome})")
    ax.legend(fontsize=7.5)
    save(fig, C.FIGURES / f"09_cate_distributions{sfx}.png")


# ============================================================================ 6. interprétabilité
def stage_interpret(df, res, outcome=C.MAIN_OUTCOME):
    models = joblib.load(C.MODELS / f"cate_models_{outcome}.joblib")
    preds, _ = load_preds(outcome)
    Xv, _, _ = arrays(df, "valid", outcome)
    Xte, tte, yte = arrays(df, "test", outcome)
    best = res["evaluation"][outcome]["selected_on_valid"]
    # SHAP : sur le modèle final du DR-Learner (un seul modèle d'arbres qui prédit directement le CATE)
    shap_model = "DR-Learner LGBM"
    rng = np.random.default_rng(C.SEED)
    idx = rng.choice(len(Xte), C.N_SHAP, replace=False)
    sv = I.shap_values_tree(models[shap_model].model, Xte[idx])
    imp = tab(I.shap_importance(sv), f"shap_cate_importance_{outcome}")
    import shap
    shap.summary_plot(sv * 100, Xte[idx], feature_names=C.FEATURES, show=False, max_display=12)
    fig = plt.gcf()
    fig.suptitle(f"SHAP du modèle de CATE ({shap_model}) — contributions en points de %", fontsize=10)
    save(fig, C.FIGURES / "10_shap_cate.png")

    # Arbre de synthèse : ajusté sur la VALIDATION (prédictions du modèle retenu), GATE mesurés sur le TEST
    tree, txt, r2 = I.surrogate_tree(Xv, preds["valid"][best])
    (C.TABLES / f"surrogate_tree_{outcome}.txt").write_text(txt)
    leaves = tab(I.leaf_gates(tree, Xte, yte, tte), f"surrogate_tree_leaf_gates_{outcome}")
    # Dépendance partielle (top 3 SHAP)
    top3 = imp.variable.head(3).tolist()
    pdp = I.partial_dependence(models[shap_model].predict, Xte, top3)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, f in zip(axes, top3):
        g, v = pdp[f]
        ax.plot(g, v * 100, color=PALETTE[0], lw=2)
        ax.set_xlabel(f)
        ax.set_title(f"Dépendance partielle : {f}", fontsize=9.5)
    axes[0].set_ylabel("CATE moyen prédit (pts %)")
    fig.tight_layout()
    save(fig, C.FIGURES / "11_pdp_cate.png")

    # Figure GATE par feuille
    fig, ax = plt.subplots(figsize=(7, 3.8))
    lv = leaves.reset_index(drop=True)
    ax.errorbar(lv.obs_gate * 100, range(len(lv)), xerr=[(lv.obs_gate - lv.ci_low) * 100, (lv.ci_high - lv.obs_gate) * 100],
                fmt="o", color=PALETTE[0], capsize=3, label="Effet expérimental (test)")
    ax.scatter(lv.pred_tree * 100, range(len(lv)), marker="D", color=PALETTE[1], zorder=3, label="Prédit (arbre)")
    ax.set_yticks(range(len(lv)), [f"Feuille {l} ({s:.0%})" for l, s in zip(lv.leaf, lv.share)], fontsize=8)
    ax.axvline(res["ate"][outcome]["diff_in_means"]["ate"] * 100, color=GREY, ls="--", lw=1)
    ax.set_xlabel("Effet (points de %)")
    ax.set_title(f"Segments de l'arbre de synthèse (profondeur 3, R² = {r2:.2f})")
    ax.legend(fontsize=8)
    save(fig, C.FIGURES / "12_surrogate_tree_segments.png")

    res.setdefault("interpret", {})[outcome] = dict(
        shap_model=shap_model, shap_importance=imp.to_dict(orient="records"), surrogate_r2=r2,
        surrogate_tree=txt, leaf_gates=leaves.to_dict(orient="records"), pdp_features=top3)
    log(f"interprétabilité : top SHAP = {top3}")


# ============================================================================ 7. stabilité
def stage_stability(df, res, outcome=C.MAIN_OUTCOME):
    Xtr, ttr, ytr = arrays(df, "train", outcome)
    Xv, tv, yv = arrays(df, "valid", outcome)
    Xte, tte, yte = arrays(df, "test", outcome)
    ev, ete = e_of(df, "valid"), e_of(df, "test")
    wte = E.ipw_weights(tte, ete)
    _, ex = load_preds(outcome)
    phi = L.dr_pseudo_outcome(yte, tte, ex["mu0_test"], ex["mu1_test"], ete)
    pn = res["models"][outcome].get("optuna_nuisance_best")
    pf = res["models"][outcome].get("optuna_final_best")
    runs = {"T-Learner LGBM": [], "DR-Learner LGBM": []}
    rows = []
    for r in range(C.N_STABILITY_RUNS):
        rng = np.random.default_rng(100 + r)
        i = rng.random(len(ytr)) < 0.5                       # sous-échantillon de 50 % du train, graine différente
        tl = L.TLearner("lgbm", {**(pn or {}), "random_state": 100 + r} if pn else None,
                        {**(pn or {}), "random_state": 100 + r} if pn else None)
        tl.fit(Xtr[i], ttr[i], ytr[i], Xv, tv, yv)
        nuis = L.crossfit_nuisance(Xtr[i], ttr[i], ytr[i], params=pn, seed=100 + r)
        mu0v, mu1v = tl.predict_mu(Xv)
        dr = L.DRLearner(pf).fit(Xtr[i], ttr[i], ytr[i], Xv, tv, yv, nuis=nuis,
                                 nuis_v=(mu0v, mu1v, None, ev))
        for k, m in (("T-Learner LGBM", tl), ("DR-Learner LGBM", dr)):
            p = m.predict(Xte)
            runs[k].append(p)
            met = E.summary_metrics(E.rank_order(p), yte, tte, wte)
            g, tests = E.gate_by_quantile(p, yte, tte, phi)
            rows.append(dict(model=k, run=r, **met, d10_minus_d1=tests["d10_minus_d1"]))
        log(f"  stabilité run {r} terminé")
    st = tab(pd.DataFrame(rows), f"stability_runs_{outcome}")
    summ = []
    for k, ps in runs.items():
        P_ = np.array(ps)
        sp = pd.DataFrame(P_.T).corr(method="spearman").values
        top = [set(E.rank_order(p)[: len(p) // 10]) for p in ps]
        jac = [len(top[a] & top[b]) / len(top[a] | top[b]) for a in range(len(ps)) for b in range(a + 1, len(ps))]
        dec = [E.quantile_labels(p, 10) for p in ps]
        same_dec = [np.mean(dec[a] == dec[b]) for a in range(len(ps)) for b in range(a + 1, len(ps))]
        s = st[st.model == k]
        summ.append(dict(model=k, mean_spearman=float(sp[np.triu_indices(len(ps), 1)].mean()),
                         min_spearman=float(sp[np.triu_indices(len(ps), 1)].min()),
                         mean_top10_jaccard=float(np.mean(jac)), mean_same_decile=float(np.mean(same_dec)),
                         qini_norm_mean=float(s.qini_norm.mean()), qini_norm_sd=float(s.qini_norm.std()),
                         d10_d1_mean=float(s.d10_minus_d1.mean()), d10_d1_sd=float(s.d10_minus_d1.std())))
    summ = tab(pd.DataFrame(summ), f"stability_summary_{outcome}")
    # Sous-échantillons du test : la structure des effets se retrouve-t-elle dans deux moitiés indépendantes ?
    preds, _ = load_preds(outcome)
    best = res["evaluation"][outcome]["selected_on_valid"]
    rng = np.random.default_rng(3)
    half = rng.random(len(yte)) < 0.5
    hrows = []
    for h, msk in (("moitié A", half), ("moitié B", ~half)):
        g, tests = E.gate_by_quantile(preds["test"][best][msk], yte[msk], tte[msk], phi[msk])
        hrows += [dict(half=h, **r) for r in g.to_dict(orient="records")]
    tab(pd.DataFrame(hrows), f"stability_test_halves_{outcome}")
    res.setdefault("stability", {})[outcome] = dict(summary=summ.to_dict(orient="records"))

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, k in enumerate(runs):
        s = st[st.model == k]
        ax.scatter(np.full(len(s), i) + np.linspace(-0.08, 0.08, len(s)), s.qini_norm, color=PALETTE[i], s=40, label=k)
    ax.axhline(0, color=GREY, ls="--", lw=1)
    ax.set_xticks(range(len(runs)), list(runs))
    ax.set_ylabel("Qini normalisé (test)")
    ax.set_title(f"Stabilité : {C.N_STABILITY_RUNS} entraînements (50 % du train, graines différentes)")
    save(fig, C.FIGURES / "13_stability.png")


# ============================================================================ 8. politique de ciblage
def stage_policy(df, res, outcome=C.MAIN_OUTCOME):
    preds, ex = load_preds(outcome)
    _, tte, yte = arrays(df, "test", outcome)
    e = e_of(df, "test")
    best = res["evaluation"][outcome]["selected_on_valid"]
    scores = {f"Uplift — {best}": preds["test"][best],
              "Uplift — Logit interactions": preds["test"]["Logit interactions"],
              "Réponse — P(Y=1 | T=1, X)": ex["mu1_test"],
              "Aléatoire": np.random.default_rng(5).random(len(yte))}
    if "T-Learner LGBM" != best:
        scores["Uplift — T-Learner LGBM"] = preds["test"]["T-Learner LGBM"]
    pol = tab(P.policy_table(scores, yte, tte, e, ex["mu0_test"], ex["mu1_test"], C.POLICY_FRACTIONS,
                             n_boot=C.N_BOOT), f"policy_values_{outcome}")
    prof = tab(P.profit_scenarios(pol, C.COST_PER_TREATED, C.VALUE_PER_CONVERSION), f"profit_scenarios_{outcome}")
    all_inc = float(pol.loc[pol.policy == "Treat All", "inc_conv_per_1M_dr"].iloc[0])
    capture = (pol[pol.policy == f"Uplift — {best}"]
               .assign(share_of_treat_all=lambda d: d.inc_conv_per_1M_dr / all_inc))
    res.setdefault("policy", {})[outcome] = dict(
        table=pol.to_dict(orient="records"), profit=prof.to_dict(orient="records"), treat_all_inc_per_1M=all_inc,
        capture_best=capture[["fraction", "share_of_treat_all"]].to_dict(orient="records"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    for i, (name, _) in enumerate(scores.items()):
        d = pol[pol.policy == name].sort_values("fraction")
        x = np.r_[0, d.fraction * 100, 100]
        yv_ = np.r_[0, d.inc_conv_per_1M_dr, all_inc]
        lo = np.r_[0, d.inc_lo_dr, pol.loc[pol.policy == "Treat All", "inc_lo_dr"].iloc[0]]
        hi = np.r_[0, d.inc_hi_dr, pol.loc[pol.policy == "Treat All", "inc_hi_dr"].iloc[0]]
        col = GREY if name == "Aléatoire" else PALETTE[i]
        ax.plot(x, yv_, "o-", ms=3.5, color=col, lw=1.8, label=name)
        ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
    ax.set_xlabel("Part de la population traitée (%)")
    ax.set_ylabel(f"{'Conversions' if outcome == 'conversion' else 'Visites'} incrémentales / 1 M utilisateurs")
    ax.set_title(f"Valeur des politiques (DR, test, IC 95 %) — {outcome}")
    ax.legend(fontsize=7.5)
    ax = axes[1]
    d = pol[pol.policy == f"Uplift — {best}"].sort_values("fraction")
    eff = d.inc_conv_per_1M_dr / (d.fraction * 1_000_000) * 1000
    dr_ = pol[pol.policy == "Réponse — P(Y=1 | T=1, X)"].sort_values("fraction")
    eff_r = dr_.inc_conv_per_1M_dr / (dr_.fraction * 1_000_000) * 1000
    ax.plot(d.fraction * 100, eff, "o-", color=PALETTE[0], label=f"Uplift — {best}")
    ax.plot(dr_.fraction * 100, eff_r, "o-", color=PALETTE[2], label="Réponse — P(Y=1|T=1,X)")
    ax.axhline(all_inc / 1_000_000 * 1000, color=GREY, ls="--", lw=1, label="Treat All")
    ax.set_xlabel("Part de la population traitée (%)")
    ax.set_ylabel(f"{'Conversions' if outcome == 'conversion' else 'Visites'} incrémentales / 1 000 traités")
    ax.set_title("Efficacité marginale du ciblage")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, C.FIGURES / ("14_policy_values.png" if outcome == C.MAIN_OUTCOME else f"14_policy_values_{outcome}.png"))
    log(f"politique : Treat All = {all_inc:.0f} conv. incrémentales / 1 M")


# ============================================================================ 9. variables instrumentales
def stage_iv(df, res):
    out = {}
    for oc in C.OUTCOMES:
        y_, d_, z_ = df[oc].to_numpy(float), df[C.EXPOSURE].to_numpy(float), df[C.TREATMENT].to_numpy(float)
        out[oc] = IV.wald_iv(y_, d_, z_)
        out[oc]["weighted"] = IV.wald_iv(y_, d_, z_, w=E.ipw_weights(z_, np.load(PROP_FILE)))
        log(f"IV {oc} : LATE={out[oc]['late']:.5f}, 1er étage F={out[oc]['first_stage_F']:.0f}")
    res["iv"] = out
    tab(pd.DataFrame([dict(outcome=k, **v) for k, v in out.items()]), "iv_late_exposure")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, oc in zip(axes, C.OUTCOMES):
        r = out[oc]
        rw = r["weighted"]
        names = ["ITT (affectation, IPW e(x))", "LATE (exposition, VI, IPW e(x))", "Exposés − non exposés (naïf)"]
        vals = [rw["itt_y"], rw["late"], r["naive_exposed_vs_unexposed"]]
        err = [1.96 * rw["se_itt_y"], 1.96 * rw["se"], 0]
        ax.barh(names[::-1], np.array(vals[::-1]) * 100, xerr=np.array(err[::-1]) * 100,
                color=[PALETTE[1], PALETTE[2], PALETTE[0]], height=0.55, capsize=3)
        ax.set_xlabel("Effet (points de %)")
        ax.set_title(f"{oc} : ITT vs effet de l'exposition")
    fig.tight_layout()
    save(fig, C.FIGURES / "15_iv_exposure.png")


# ============================================================================ 10. robustesse
def stage_robustness(df, res):
    """ATE avec propension estimée e(X) (base agrégeant plusieurs tests) et cohérence conversion / visite."""
    out = {}
    _, tte, _ = arrays(df, "test", "conversion")
    e_hat = e_of(df, "test")
    for oc in C.OUTCOMES:
        if not (PRED_DIR / f"{oc}.npz").exists():
            continue
        _, ex = load_preds(oc)
        _, _, yte = arrays(df, "test", oc)
        e = float(tte.mean())
        out[oc] = dict(
            diff_in_means_test=A.diff_in_means(yte, tte)["ate"],
            aipw_constant_e=A.aipw_ate(yte, tte, ex["mu0_test"], ex["mu1_test"], e),
            aipw_estimated_e=A.aipw_ate(yte, tte, ex["mu0_test"], ex["mu1_test"], e_hat),
            ipw_estimated_e=float(np.mean(yte * tte / e_hat - yte * (1 - tte) / (1 - e_hat))),
        )
    out["e_hat_quantiles"] = {q: float(np.quantile(e_hat, q)) for q in (0.01, 0.1, 0.5, 0.9, 0.99)}
    if (PRED_DIR / "visit.npz").exists():
        pc, _ = load_preds("conversion")
        pv, _ = load_preds("visit")
        out["spearman_cate_conversion_vs_visit"] = {
            k: float(pd.Series(pc["test"][k]).corr(pd.Series(pv["test"][k]), method="spearman"))
            for k in pc["test"] if k in pv["test"]}
    res["robustness"] = out
    log(f"robustesse : {json.dumps({k: v for k, v in out.items() if k in C.OUTCOMES}, default=float)[:300]}")


# ============================================================================ 11. uplift vs réponse
def stage_compare(df, res, outcome=C.MAIN_OUTCOME):
    """Le ciblage par uplift fait-il mieux qu'un ciblage par probabilité de conversion ? Différences
    appariées de conversions incrémentales (score AIPW), recouvrement des populations ciblées."""
    preds, ex = load_preds(outcome)
    _, tte, yte = arrays(df, "test", outcome)
    e = e_of(df, "test")
    best = res["evaluation"][outcome]["selected_on_valid"]
    g = (ex["mu1_test"] + tte * (yte - ex["mu1_test"]) / e) - (ex["mu0_test"] + (1 - tte) * (yte - ex["mu0_test"]) / (1 - e))
    up, rp = preds["test"][best], ex["mu1_test"]
    rows = []
    for f in C.POLICY_FRACTIONS:
        pu, pr = P.top_fraction_policy(up, f), P.top_fraction_policy(rp, f)
        d = (pu - pr) * g
        se = d.std(ddof=1) / np.sqrt(len(d))
        both = (pu * pr).sum() / pu.sum()
        only_u, only_r = (pu * (1 - pr)) == 1, (pr * (1 - pu)) == 1
        rows.append(dict(fraction=f, diff_inc_per_1M=d.mean() * 1e6, ci_low=(d.mean() - 1.96 * se) * 1e6,
                         ci_high=(d.mean() + 1.96 * se) * 1e6, overlap_share=both,
                         gate_only_uplift=float(g[only_u].mean()) if only_u.any() else np.nan,
                         gate_only_response=float(g[only_r].mean()) if only_r.any() else np.nan))
    cmp_ = tab(pd.DataFrame(rows), f"uplift_vs_response_{outcome}")
    # Typologie : effet et taux de base par décile de réponse (sure things vs persuadables)
    lab = E.quantile_labels(rp, 10)
    typ = []
    for q in range(10):
        s_ = lab == q
        typ.append(dict(response_decile=f"D{q+1}", mean_p1=float(rp[s_].mean()), mean_p0=float(ex["mu0_test"][s_].mean()),
                        aipw_effect=float(g[s_].mean()), se=float(g[s_].std() / np.sqrt(s_.sum())),
                        relative_effect=float(g[s_].mean() / max(1e-12, ex["mu0_test"][s_].mean()))))
    typ = tab(pd.DataFrame(typ), f"effect_by_response_decile_{outcome}")
    res.setdefault("compare", {})[outcome] = dict(
        spearman_uplift_response=float(pd.Series(up).corr(pd.Series(rp), method="spearman")),
        table=cmp_.to_dict(orient="records"), by_response_decile=typ.to_dict(orient="records"))
    log(f"uplift vs réponse : Spearman = {res['compare'][outcome]['spearman_uplift_response']:.3f}")


# ============================================================================ main
STAGES = ["data", "validation", "propensity", "ate", "models", "evaluation", "interpret", "stability", "policy", "iv",
          "visit", "robustness", "compare"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--fast", action="store_true", help="budgets réduits (tests)")
    args = ap.parse_args()
    if args.fast:
        C.N_BOOT, C.OPTUNA_TRIALS, C.N_STABILITY_RUNS, C.N_CAUSAL_FOREST = 30, 3, 2, 100_000
    df = get_data(args.synthetic)
    res = load_results()
    res["synthetic"] = bool(args.synthetic)
    for st in args.stages.split(","):
        log(f"=== étape {st}")
        if st == "visit":
            stage_models(df, res, outcome="visit", tune=False, with_cf=True)
            stage_evaluation(df, res, outcome="visit")
            stage_policy(df, res, outcome="visit")
        else:
            globals()[f"stage_{st}"](df, res)
        save_results(res)
    log("terminé")


if __name__ == "__main__":
    main()
