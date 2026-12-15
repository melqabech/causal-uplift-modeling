"""Chargement, contrôle d'intégrité, jeu synthétique de développement et partition."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

DTYPES = {**{f: "float32" for f in C.FEATURES},
          C.TREATMENT: "int8", "conversion": "int8", "visit": "int8", C.EXPOSURE: "int8"}


def load_criteo(path=C.RAW_FILE, nrows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=DTYPES, nrows=nrows)
    missing = set(DTYPES) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")
    return df[list(DTYPES)]


def make_synthetic(n: int = 1_400_000, seed: int = C.SEED) -> pd.DataFrame:
    """Jeu SYNTHÉTIQUE au schéma Criteo, utilisé uniquement pour tester le pipeline.

    Les effets sont simulés (hétérogénéité connue sur f2, f8) : aucun résultat issu de ces
    données ne doit être présenté comme un résultat Criteo.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12)).astype("float32")
    X[:, 0] = np.round(np.abs(X[:, 0]) * 3, 0)                 # variable discrète
    t = (rng.random(n) < 0.85).astype("int8")
    base_v = -3.2 + 0.6 * X[:, 1] + 0.4 * X[:, 3]
    tau_v = 0.25 + 0.20 * (X[:, 2] > 0.5)
    visit = (rng.random(n) < 1 / (1 + np.exp(-(base_v + t * tau_v)))).astype("int8")
    base_c = -6.3 + 0.5 * X[:, 1] + 0.3 * X[:, 4]
    tau_c = 0.35 + 0.6 * (X[:, 2] > 0.5) - 0.3 * (X[:, 8] < -1)
    conv = ((rng.random(n) < 1 / (1 + np.exp(-(base_c + t * tau_c + 1.5 * visit))))).astype("int8")
    expo = (t * (rng.random(n) < 1 / (1 + np.exp(-(-3.3 + 0.8 * X[:, 5]))))).astype("int8")
    df = pd.DataFrame(X, columns=C.FEATURES)
    df[C.TREATMENT], df["conversion"], df["visit"], df[C.EXPOSURE] = t, conv, visit, expo
    return df


def integrity_report(df: pd.DataFrame) -> dict:
    rep = {
        "n_rows": int(len(df)),
        "expected_rows_v2_1": C.EXPECTED_ROWS,
        "is_corrected_version": bool(len(df) == C.EXPECTED_ROWS),
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicated_rows": int(df.duplicated().sum()),
        "treatment_share": float(df[C.TREATMENT].mean()),
        "conversion_rate": float(df["conversion"].mean()),
        "visit_rate": float(df["visit"].mean()),
        "exposure_rate": float(df[C.EXPOSURE].mean()),
        "exposure_in_control": int(df.loc[df[C.TREATMENT] == 0, C.EXPOSURE].sum()),
        "conversion_without_visit": int(((df["conversion"] == 1) & (df["visit"] == 0)).sum()),
        "binary_columns_ok": bool(all(set(np.unique(df[c])) <= {0, 1}
                                      for c in [C.TREATMENT, "conversion", "visit", C.EXPOSURE])),
        "n_unique_per_feature": {f: int(df[f].nunique()) for f in C.FEATURES},
    }
    return rep


def split(df: pd.DataFrame, seed: int = C.SEED) -> pd.Series:
    """Partition train / valid / test stratifiée sur (T, conversion, visit)."""
    rng = np.random.default_rng(seed)
    strata = df[C.TREATMENT].astype(int) * 4 + df["conversion"].astype(int) * 2 + df["visit"].astype(int)
    part = np.empty(len(df), dtype=object)
    cuts = np.cumsum([C.SPLIT["train"], C.SPLIT["valid"]])
    for s in np.unique(strata):
        idx = np.flatnonzero(strata.values == s)
        rng.shuffle(idx)
        a, b = (cuts * len(idx)).astype(int)
        part[idx[:a]], part[idx[a:b]], part[idx[b:]] = "train", "valid", "test"
    return pd.Series(part, index=df.index, name="split")
