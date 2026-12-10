"""Step 2: fit a LogisticRegression model and save it.

Run:  python -m src.train
"""

import json
import sys

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src import config
from src.preprocessing import build_preprocessor, load_csv, missing_report, prepare_features


def build_model() -> Pipeline:
    """Preprocessing + LogisticRegression in one object (saved together)."""
    return Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def train(data_path=config.DATA_PATH,
          model_path=config.MODEL_PATH,
          metrics_path=config.METRICS_PATH,
          verbose: bool = True) -> dict:
    """Train on a CSV, evaluate on a hold-out set, save the model and metrics."""
    df = load_csv(data_path)
    if config.TARGET not in df.columns:
        raise ValueError(f"Training CSV needs a '{config.TARGET}' column.")
    df = df.dropna(subset=[config.TARGET])

    if verbose:
        print(f"Loaded {len(df)} passengers from {data_path}")
        print("\nMissing values in feature columns (filled by the pipeline):")
        print(missing_report(df).to_string())

    X = prepare_features(df)
    y = df[config.TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    model = build_model()
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    cv = cross_val_score(build_model(), X, y, cv=config.CV_FOLDS, scoring="accuracy")

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "cv_accuracy_mean": round(float(cv.mean()), 4),
        "cv_accuracy_std": round(float(cv.std()), 4),
        "baseline_accuracy_always_not_survived": round(float((y_test == 0).mean()), 4),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))

    if verbose:
        print_summary(model, metrics)
        print(f"\nModel saved to   {model_path}")
        print(f"Metrics saved to {metrics_path}")
    return metrics


def print_summary(model: Pipeline, m: dict) -> None:
    print("\nHold-out test results:")
    print(f"  Accuracy : {m['accuracy']:.3f}  "
          f"(always predicting 'did not survive' gives {m['baseline_accuracy_always_not_survived']:.3f})")
    print(f"  Precision: {m['precision']:.3f}")
    print(f"  Recall   : {m['recall']:.3f}")
    print(f"  F1 score : {m['f1']:.3f}")
    print(f"  ROC AUC  : {m['roc_auc']:.3f}")
    print(f"  {config.CV_FOLDS}-fold CV accuracy: {m['cv_accuracy_mean']:.3f} +/- {m['cv_accuracy_std']:.3f}")
    (tn, fp), (fn, tp) = m["confusion_matrix"]
    print(f"  Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")

    names = model.named_steps["preprocess"].get_feature_names_out()
    coefs = model.named_steps["model"].coef_[0]
    order = np.argsort(-np.abs(coefs))[:6]
    print("\nStrongest effects (positive = more likely to survive):")
    for i in order:
        print(f"  {names[i]:<22} {coefs[i]:+.2f}")


if __name__ == "__main__":
    try:
        train()
    except (FileNotFoundError, ValueError) as err:
        sys.exit(f"Error: {err}")
