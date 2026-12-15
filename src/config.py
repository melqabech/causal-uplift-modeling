"""Paramètres globaux du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

RAW_FILE = DATA_RAW / "criteo-research-uplift-v2.1.csv.gz"
EXPECTED_ROWS = 13_979_592          # version corrigée (erratum Criteo) ; la v1 comptait 25,3 M lignes

FEATURES = [f"f{i}" for i in range(12)]
TREATMENT = "treatment"             # affectation randomisée -> traitement principal (ITT)
EXPOSURE = "exposure"               # exposition effective (post-affectation) -> extension IV uniquement
OUTCOMES = ["conversion", "visit"]  # conversion = résultat principal, visit = secondaire
MAIN_OUTCOME = "conversion"

SEED = 42
# Partition stratifiée sur (treatment, conversion, visit) : la randomisation est conservée dans chaque bloc.
SPLIT = {"train": 0.50, "valid": 0.20, "test": 0.30}

# Budgets de calcul (4 CPU, 15 Go) : les estimations "moyennes" utilisent toutes les lignes,
# les modèles les plus coûteux utilisent des sous-échantillons aléatoires documentés.
N_LOGIT_INFERENCE = 3_000_000       # régression logistique avec interactions (statsmodels)
N_PROPENSITY_DIAG = 3_000_000       # diagnostic P(T|X)
N_CAUSAL_FOREST = 600_000           # Causal Forest (EconML)
N_SHAP = 30_000
N_BOOT = 200                        # bootstrap (poids de Poisson, appariés entre modèles)
N_STABILITY_RUNS = 3
OPTUNA_TRIALS = 15
N_OPTUNA_SUBSAMPLE = 1_500_000
DECILES = 10
POLICY_FRACTIONS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

# Hypothèses économiques purement illustratives (Criteo ne fournit ni coût ni valeur).
COST_PER_TREATED = [0.001, 0.002, 0.005]     # coût d'affectation par utilisateur traité (unités monétaires)
VALUE_PER_CONVERSION = [1.0, 2.0, 5.0]       # valeur d'une conversion incrémentale

LGBM_BASE = dict(
    n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=2000,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.9, reg_lambda=10.0,
    n_jobs=4, verbose=-1,
)
