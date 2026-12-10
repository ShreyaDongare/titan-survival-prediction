"""Paths and settings shared by every script in the project."""

from pathlib import Path

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "titanic.csv"
SAMPLE_INPUT_PATH = BASE_DIR / "data" / "new_passengers.csv"
MODEL_PATH = BASE_DIR / "models" / "titanic_model.pkl"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
PREDICTIONS_PATH = BASE_DIR / "predictions" / "predictions.csv"

# ---------- Columns ----------
TARGET = "Survived"

# Columns the model needs. Everything else in a CSV (Name, Ticket, Cabin...) is ignored.
NUMERIC_FEATURES = ["Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_FEATURES = ["Pclass", "Sex", "Embarked"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---------- Training settings ----------
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

# ---------- Output labels ----------
LABELS = {0: "Did not survive", 1: "Survived"}
