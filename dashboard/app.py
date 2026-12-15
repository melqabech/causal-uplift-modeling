"""Dashboard Streamlit — Causal Uplift Modeling (Criteo v2.1).
Lancer : streamlit run dashboard/app.py   (après python run_pipeline.py)"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
T, F = ROOT / "reports" / "tables", ROOT / "reports" / "figures"
res = json.loads((ROOT / "reports" / "results.json").read_text())
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"

st.set_page_config(page_title="Causal Uplift — Criteo", layout="wide")
st.title("Causal Uplift Modeling — effet d'une campagne publicitaire (Criteo v2.1)")
if res.get("synthetic"):
    st.error("Résultats calculés sur un jeu SYNTHÉTIQUE (test du code) — pas des résultats Criteo.")
outcome = st.sidebar.radio("Résultat", ["conversion", "visit"])
st.sidebar.caption("Toutes les métriques sont calculées sur le test (30 %), jamais utilisé pour les choix.")

a = res["ate"][outcome]["diff_in_means"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Taux traité", f"{a['rate_treated']:.3%}")
c2.metric("Taux témoin", f"{a['rate_control']:.3%}")
c3.metric("ITT (différence)", f"{a['ate']*100:.3f} pts", f"IC [{a['ci_low']*100:.3f} ; {a['ci_high']*100:.3f}]")
c4.metric("Lift relatif", f"{a['relative_lift']:.1%}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Validation RCT", "Modèles de CATE", "GATE & calibration",
                                         "Politique de ciblage", "Exposition (VI)"])
with tab1:
    v = res["validation"]
    st.write(f"max |SMD| = **{v['max_abs_smd']:.4f}** · AUC P(T|X) logistique = **{v['propensity']['auc_logistic']:.3f}**, "
             f"LightGBM = **{v['propensity']['auc_lightgbm']:.3f}** (référence permutation, p99 = {v['propensity']['auc_null_p99']:.3f})")
    st.dataframe(pd.read_csv(T / "balance_smd_ks.csv").round(4), width="stretch")
    st.image(str(F / "01_love_plot.png"))
with tab2:
    m = pd.read_csv(T / f"uplift_metrics_test_{outcome}.csv")
    sel = res["evaluation"][outcome]["selected_on_valid"]
    st.write(f"Modèle retenu **sur la validation** : **{sel}**")
    fig = go.Figure(go.Scatter(x=m.qini_norm, y=m.model, mode="markers", marker=dict(color=BLUE, size=10),
                               error_x=dict(type="data", symmetric=False, array=m.qini_norm_hi - m.qini_norm,
                                            arrayminus=m.qini_norm - m.qini_norm_lo),
                               hovertemplate="%{y}<br>Qini normalisé %{x:.3f}<extra></extra>"))
    fig.add_vline(x=0, line_dash="dash", line_color=GREY)
    fig.update_layout(height=380, xaxis_title="Qini normalisé (IC 95 % bootstrap)", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(m.round(5), width="stretch")
    sfx = "" if outcome == "conversion" else "_visit"
    st.image(str(F / f"05_qini_uplift_curves{sfx}.png"))
with tab3:
    g = pd.read_csv(T / f"gate_deciles_{outcome}.csv")
    model = st.selectbox("Modèle", g.model.unique(), index=list(g.model.unique()).index(sel))
    d = g[g.model == model]
    fig = go.Figure()
    fig.add_bar(x=d.group, y=d.obs_gate * 100, name="GATE observé", marker_color=BLUE,
                error_y=dict(type="data", array=1.96 * d.se * 100))
    fig.add_scatter(x=d.group, y=d.pred_mean * 100, name="CATE prédit", mode="lines+markers", line_color=ORANGE)
    fig.update_layout(height=400, yaxis_title="Effet (points de %)", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    h = pd.read_csv(T / f"cate_heterogeneity_tests_{outcome}.csv")
    st.dataframe(h[["model", "alpha_ate", "beta_het", "se_beta", "p_beta_gt0_holm", "gate_d10_minus_d1",
                    "p_d10_d1_holm", "autoc"]].round(5), width="stretch")
with tab4:
    p = pd.read_csv(T / f"policy_values_{outcome}.csv")
    fig = go.Figure()
    allv = p.loc[p.policy == "Treat All", "inc_conv_per_1M_dr"].iloc[0]
    for i, name in enumerate([x for x in p.policy.unique() if x not in ("Treat None", "Treat All")]):
        d = p[p.policy == name].sort_values("fraction")
        fig.add_scatter(x=[0, *d.fraction * 100, 100], y=[0, *d.inc_conv_per_1M_dr, allv], name=name,
                        mode="lines+markers")
    fig.update_layout(height=420, xaxis_title="Population traitée (%)",
                      yaxis_title="Conversions incrémentales / 1 M (DR)", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Simulation économique (hypothèses illustratives)")
    cost = st.slider("Coût par utilisateur traité", 0.0, 0.01, 0.002, 0.0005, format="%.4f")
    val = st.slider("Valeur d'une conversion incrémentale", 0.1, 10.0, 2.0, 0.1)
    p["profit"] = val * p.inc_conv_per_1M_dr - cost * p.n_treated_share * 1_000_000
    st.dataframe(p.sort_values("profit", ascending=False)[["policy", "fraction", "inc_conv_per_1M_dr", "profit"]]
                 .head(10).round(1), width="stretch")
    st.caption("Criteo ne fournit ni coût ni valeur : ces chiffres sont des scénarios, pas un ROI.")
with tab5:
    iv = res["iv"][outcome]
    st.write(f"Exposition chez les traités : **{iv['compliance_treated']:.1%}**, chez les témoins : "
             f"**{iv['compliance_control']:.2%}** · F du premier étage = {iv['first_stage_F']:.0f}")
    st.write(f"LATE (effet de l'exposition chez les compliers) = **{iv['late']*100:.3f} pts** "
             f"[{iv['ci_low']*100:.3f} ; {iv['ci_high']*100:.3f}] vs comparaison naïve exposés/non exposés "
             f"{iv['naive_exposed_vs_unexposed']*100:.3f} pts (biaisée : l'exposition n'est pas randomisée).")
    st.image(str(F / "15_iv_exposure.png"))
