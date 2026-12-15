"""Construit les 5 notebooks de présentation à partir des artefacts du pipeline (tables, figures, results.json).
Usage : python tools/build_notebooks.py  puis  jupyter nbconvert --execute --inplace notebooks/*.ipynb"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)

SETUP = """import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display, Markdown
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
T, F = ROOT / "reports" / "tables", ROOT / "reports" / "figures"
R = json.loads((ROOT / "reports" / "results.json").read_text())
def tab(name, **kw): return pd.read_csv(T / f"{name}.csv", **kw)
def fig(name): display(Image(filename=str(F / name)))"""


def build(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_code_cell(SETUP)]
    for kind, src in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB / name)


def md(s):
    return ("md", s)


def code(s):
    return ("code", s)


from notebook_texts import TEXTS  # noqa: E402  (textes d'interprétation, rédigés après exécution)

build("01_donnees_validation_experimentale.ipynb", [
    md(TEXTS["01_intro"]),
    code('tab("data_dictionary")'),
    code('{k: v for k, v in R["data"].items() if k not in ("n_unique_per_feature", "split_balance")}'),
    code('pd.DataFrame(R["data"]["split_balance"]).T'),
    md(TEXTS["01_smd"]),
    code('tab("balance_smd_ks").round(4)'),
    code('fig("01_love_plot.png")'),
    code('fig("02_distributions_by_group.png")'),
    md(TEXTS["01_propensity"]),
    code('{k: v for k, v in R["validation"]["propensity"].items() if k != "coef_std"}'),
    code('fig("03_propensity_diagnostic.png")'),
    code('tab("propensity_calibration_test").round(4)'),
    code('fig("03b_propensity_deciles.png")'),
    md(TEXTS["01_post"]),
    code('tab("post_randomisation_checks").round(5)'),
    code('tab("exposure_profile_smd").round(3)'),
    md(TEXTS["01_conclusion"]),
])

build("02_itt_benchmark_econometrique.ipynb", [
    md(TEXTS["02_intro"]),
    code('tab("ate_benchmark").round(6)'),
    code('fig("04_itt_estimators.png")'),
    code('pd.DataFrame({o: R["ate"][o]["diff_in_means"] for o in R["ate"]}).round(6)'),
    md(TEXTS["02_conclusion"]),
])

build("03_modeles_cate.ipynb", [
    md(TEXTS["03_intro"]),
    code('pd.Series(R["models"]["conversion"]["timings_s"]).round(0).rename("secondes")'),
    code('R["models"]["conversion"]["optuna_nuisance_best"], R["models"]["conversion"].get("optuna_final_best")'),
    code('tab("logistic_regularization_conversion")'),
    md(TEXTS["03_logit"]),
    code('tab("interaction_logit_conversion").round(4)'),
    code('R["models"]["conversion"]["interaction_wald"]'),
    md(TEXTS["03_distrib"]),
    code('tab("cate_distribution_conversion").round(5)'),
    code('fig("09_cate_distributions.png")'),
    code('tab("cate_rank_correlation_conversion")'),
])

build("04_evaluation_interpretabilite.ipynb", [
    md(TEXTS["04_intro"]),
    code('tab("uplift_metrics_valid_conversion").round(4)'),
    code('tab("uplift_metrics_test_conversion").round(4)'),
    code('fig("05_qini_uplift_curves.png")'),
    code('fig("06_qini_ci.png")'),
    code('tab("uplift_paired_diff_conversion").round(4)'),
    md(TEXTS["04_gate"]),
    code('g = tab("gate_deciles_conversion"); g[g.model == R["evaluation"]["conversion"]["selected_on_valid"]].round(5)'),
    code('fig("07_gate_deciles.png")'),
    code('tab("cate_heterogeneity_tests_conversion").round(5)'),
    code('fig("08_cate_calibration_toc.png")'),
    md(TEXTS["04_interp"]),
    code('tab("shap_cate_importance_conversion")'),
    code('fig("10_shap_cate.png")'),
    code('print((T / "surrogate_tree_conversion.txt").read_text())'),
    code('tab("surrogate_tree_leaf_gates_conversion").round(5)'),
    code('fig("12_surrogate_tree_segments.png")'),
    code('fig("11_pdp_cate.png")'),
    md(TEXTS["04_stab"]),
    code('tab("stability_summary_conversion").round(4)'),
    code('tab("stability_runs_conversion").round(4)'),
    code('fig("13_stability.png")'),
    code('h = tab("stability_test_halves_conversion"); h.pivot(index="group", columns="half", values="obs_gate").round(5)'),
])

build("05_politique_iv_robustesse.ipynb", [
    md(TEXTS["05_intro"]),
    code('p = tab("policy_values_conversion"); p[p.fraction.isin([0, 0.1, 0.2, 0.3, 0.5, 1.0])].round(1)'),
    code('fig("14_policy_values.png")'),
    code('pd.DataFrame(R["policy"]["conversion"]["capture_best"]).round(3)'),
    code('tab("profit_scenarios_conversion").round(1)'),
    md("### Uplift ou modèle de réponse ?\n\nDifférences appariées de conversions incrémentales (uplift − réponse) pour 1 M, et effet AIPW par décile de probabilité de conversion."),
    code('R["compare"]["conversion"]["spearman_uplift_response"], R["compare"]["visit"]["spearman_uplift_response"]'),
    code('tab("uplift_vs_response_conversion").round(4)'),
    code('tab("effect_by_response_decile_conversion").round(6)'),
    code('tab("uplift_vs_response_visit").round(4)'),
    md(TEXTS["05_iv"]),
    code('pd.DataFrame({o: {k: v for k, v in R["iv"][o].items() if k != "weighted"} for o in R["iv"]}).T'),
    code('pd.DataFrame({o: R["iv"][o]["weighted"] for o in R["iv"]}).T'),
    code('fig("15_iv_exposure.png")'),
    md(TEXTS["05_visit"]),
    code('tab("uplift_metrics_test_visit").round(4)'),
    code('tab("cate_heterogeneity_tests_visit").round(5)'),
    code('fig("05_qini_uplift_curves_visit.png")'),
    code('fig("07_gate_deciles_visit.png")'),
    code('fig("14_policy_values_visit.png")'),
    md(TEXTS["05_robust"]),
    code('R["robustness"]'),
    md(TEXTS["05_conclusion"]),
])
print("notebooks écrits dans", NB)
