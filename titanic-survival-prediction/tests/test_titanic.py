"""Basic tests. Run with:  pytest"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.predict import predict_dataframe, run
from src.preprocessing import check_required_columns, load_csv, prepare_features
from src.train import train


def test_prepare_features_keeps_only_model_columns_and_cleans_text():
    df = pd.DataFrame(
        {
            "Pclass": ["1", 3],
            "Sex": [" Male ", "FEMALE"],
            "Age": ["22", "unknown"],
            "SibSp": [0, 1],
            "Parch": [0, 0],
            "Fare": [7.25, None],
            "Embarked": ["s", " C"],
            "Name": ["a", "b"],
        }
    )
    X = prepare_features(df)
    assert list(X.columns) == config.FEATURES
    assert list(X["Sex"]) == ["male", "female"]
    assert list(X["Embarked"]) == ["S", "C"]
    assert X["Age"].isna().tolist() == [False, True]   # "unknown" became missing


def test_missing_required_column_raises():
    with pytest.raises(ValueError, match="Fare"):
        check_required_columns(pd.DataFrame({"Pclass": [1]}))


@pytest.fixture(scope="module")
def trained_model_path(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    model_path = folder / "model.pkl"
    metrics = train(model_path=model_path, metrics_path=folder / "metrics.json", verbose=False)
    assert metrics["accuracy"] > metrics["baseline_accuracy_always_not_survived"]
    return model_path


def test_predictions_have_expected_shape_and_values(trained_model_path, tmp_path):
    out_file = tmp_path / "out.csv"
    result = run(config.SAMPLE_INPUT_PATH, out_file, trained_model_path)

    original = load_csv(config.SAMPLE_INPUT_PATH)
    assert len(result) == len(original)                       # one prediction per row
    assert set(result["Survival_Prediction"]) <= {0, 1}
    assert result["Survival_Probability"].between(0, 1).all()
    assert out_file.exists()


def test_rows_with_missing_values_still_get_predictions(trained_model_path):
    import joblib

    model = joblib.load(trained_model_path)
    row = pd.DataFrame(
        [{"Pclass": None, "Sex": None, "Age": None, "SibSp": None,
          "Parch": None, "Fare": None, "Embarked": None}]
    )
    result = predict_dataframe(row, model)
    assert result["Survival_Prediction"].iloc[0] in (0, 1)


def test_unseen_category_does_not_crash(trained_model_path):
    import joblib

    model = joblib.load(trained_model_path)
    row = pd.DataFrame(
        [{"Pclass": 2, "Sex": "other", "Age": 30, "SibSp": 0,
          "Parch": 0, "Fare": 10.0, "Embarked": "Z"}]
    )
    assert len(predict_dataframe(row, model)) == 1
