from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYTICAL_FILE_PATH = (
    PROJECT_ROOT / "BRFSS2025_AllStates_Analytical_File.xlsx"
)

MISSING_TOKENS = {
    "",
    ".",
    "na",
    "n/a",
    "null",
    "nan",
    "<na>",
    "none",
}


def clean_depression(value):
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower()

    if text in {"1", "1.0", "yes"}:
        return 1

    if text in {"0", "0.0", "no"}:
        return 0

    return np.nan


def clean_categorical_value(value):
    if pd.isna(value):
        return np.nan

    text = str(value).strip()

    if text.lower() in MISSING_TOKENS:
        return np.nan

    return text


def make_onehot_encoder():
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            drop=None,
            sparse_output=True,
            dtype=np.float32,
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            drop=None,
            sparse=True,
            dtype=np.float32,
        )
