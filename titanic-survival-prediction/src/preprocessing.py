"""Step 1: prepare the Titanic data - handle missing values and encode categoricals."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def load_csv(path) -> pd.DataFrame:
    """Read a CSV file with a clear error if it does not exist."""
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"CSV file not found: {path}") from None


def check_required_columns(df: pd.DataFrame) -> None:
    """Make sure every column the model needs is present."""
    missing = [c for c in config.FEATURES if c not in df.columns]
    if missing:
        raise ValueError(
            f"Input is missing required column(s): {', '.join(missing)}. "
            f"Required columns: {', '.join(config.FEATURES)}"
        )


def missing_report(df: pd.DataFrame) -> pd.Series:
    """Count of missing values per feature column (only those with gaps)."""
    counts = df[config.FEATURES].isnull().sum()
    return counts[counts > 0]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the model's feature columns, tidied up.

    - numeric columns: non-numeric text becomes missing (NaN)
    - text columns: surrounding spaces removed, lower/upper case made consistent
    Missing values are NOT filled here; the imputers inside the pipeline do it,
    so training and prediction treat gaps in exactly the same way.
    """
    check_required_columns(df)
    X = df[config.FEATURES].copy()

    for col in config.NUMERIC_FEATURES + ["Pclass"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X["Sex"] = X["Sex"].astype("string").str.strip().str.lower()
    X["Embarked"] = X["Embarked"].astype("string").str.strip().str.upper()
    for col in ["Sex", "Embarked"]:
        X[col] = X[col].astype(object).where(X[col].notna(), None)
    return X


def build_preprocessor() -> ColumnTransformer:
    """Imputers + scaler for numbers, imputer + one-hot encoder for categories."""
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, config.NUMERIC_FEATURES),
            ("cat", categorical, config.CATEGORICAL_FEATURES),
        ]
    )
