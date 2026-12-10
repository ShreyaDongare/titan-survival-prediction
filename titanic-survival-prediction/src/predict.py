"""Step 3: simple CLI that loads the saved model and predicts survival for new rows.

Examples:
    python -m src.predict --input data/new_passengers.csv
    python -m src.predict --input my_passengers.csv --output results.csv
"""

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.preprocessing import load_csv, prepare_features


def load_model(path=config.MODEL_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Train one first with:  python -m src.train"
        )
    return joblib.load(path)


def predict_dataframe(df: pd.DataFrame, model) -> pd.DataFrame:
    """Return a copy of df with prediction columns added at the end."""
    X = prepare_features(df)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    out = df.copy()
    out["Survival_Prediction"] = pred
    out["Survival_Probability"] = proba.round(3)
    out["Result"] = [config.LABELS[p] for p in pred]
    return out


def run(input_path, output_path=config.PREDICTIONS_PATH, model_path=config.MODEL_PATH) -> pd.DataFrame:
    df = load_csv(input_path)
    if df.empty:
        raise ValueError("The input CSV has no rows.")
    result = predict_dataframe(df, load_model(model_path))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Titanic passenger survival from a CSV file")
    parser.add_argument("--input", "-i", required=True, help="CSV with passengers to predict")
    parser.add_argument("--output", "-o", default=str(config.PREDICTIONS_PATH),
                        help="where to save the predictions CSV (default: predictions/predictions.csv)")
    parser.add_argument("--model", "-m", default=str(config.MODEL_PATH), help="path to the saved model")
    args = parser.parse_args()

    try:
        result = run(args.input, args.output, args.model)
    except (FileNotFoundError, ValueError) as err:
        sys.exit(f"Error: {err}")

    show = [c for c in ["PassengerId", "Name"] if c in result.columns]
    show += ["Survival_Prediction", "Survival_Probability", "Result"]
    print(result[show].to_string(index=False))
    print(f"\n{len(result)} predictions saved to {args.output}")


if __name__ == "__main__":
    main()
