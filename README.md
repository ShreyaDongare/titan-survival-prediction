# Titanic Survival Prediction App

A small command-line app that reads a CSV of passengers and outputs a survival prediction for each one. It uses **scikit-learn** with a **Logistic Regression** model trained on the classic Titanic dataset.

## What it does

1. **Prepare the data**: fills missing values (Age, Embarked...) and encodes categorical columns (Sex, Pclass, Embarked).
2. **Fit and save a model**: trains `LogisticRegression`, evaluates it on a hold-out set, and saves the whole pipeline to `models/titanic_model.pkl`.
3. **Predict for new rows**: a CLI script loads the saved model, reads any CSV of passengers, and writes predictions to a new CSV.

## Project Structure

```
titanic-survival-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── titanic.csv            # training data (891 passengers)
│   └── new_passengers.csv     # sample file to predict on
├── src/
│   ├── config.py              # paths, column names, settings
│   ├── preprocessing.py       # missing values + encoding (step 1)
│   ├── train.py               # fit LogisticRegression and save it (step 2)
│   └── predict.py             # CLI: load model, predict new rows (step 3)
├── tests/
│   └── test_titanic.py
├── models/                    # saved model goes here
├── predictions/               # prediction CSVs go here
└── reports/                   # metrics.json goes here
```

## Getting Started

```bash
pip install -r requirements.txt
```

### 1. Train the model

```bash
python -m src.train
```

This prints the evaluation results and saves `models/titanic_model.pkl` and `reports/metrics.json`.

### 2. Predict survival for new passengers

```bash
python -m src.predict --input data/new_passengers.csv
```

Save to a custom file:

```bash
python -m src.predict --input my_passengers.csv --output results.csv
```

| Option | Meaning | Default |
|---|---|---|
| `--input`, `-i` | CSV file with passengers to predict (required) | none |
| `--output`, `-o` | where to save the predictions CSV | `predictions/predictions.csv` |
| `--model`, `-m` | path to the saved model | `models/titanic_model.pkl` |

### 3. Run the tests

```bash
pytest
```

## Input CSV Format

Your CSV must contain these columns. Any other columns (for example `Name` or `PassengerId`) are kept in the output but not used by the model.

| Column | Meaning |
|---|---|
| `Pclass` | Ticket class: 1, 2 or 3 |
| `Sex` | `male` or `female` |
| `Age` | Age in years |
| `SibSp` | Number of siblings/spouses aboard |
| `Parch` | Number of parents/children aboard |
| `Fare` | Ticket fare |
| `Embarked` | Port: `C`, `Q` or `S` |

Missing values are allowed in any of these columns; they are filled automatically in the same way as during training.

## Output Format

The output CSV is your input plus three columns:

| Column | Meaning |
|---|---|
| `Survival_Prediction` | `1` = survived, `0` = did not survive |
| `Survival_Probability` | model's probability of survival (0 to 1) |
| `Result` | readable label |

Example:

```
 PassengerId              Name  Survival_Prediction  Survival_Probability          Result
        1001  Test, Miss. Anna                    1                 0.953        Survived
        1002     Test, Mr. Raj                    0                 0.070 Did not survive
```

## How the Data Is Prepared

| Column type | Columns | Missing values | Encoding |
|---|---|---|---|
| Numeric | Age, SibSp, Parch, Fare | filled with the **median** | standardised (mean 0, std 1) |
| Categorical | Pclass, Sex, Embarked | filled with the **most frequent** value | **one-hot encoded** |

In the training data, 177 passengers have no Age and 2 have no Embarked value. Unknown categories seen at prediction time (for example a new port) are ignored safely instead of crashing. All of this lives inside one scikit-learn `Pipeline`, so the saved model accepts raw CSV rows directly.

## Results

Evaluated on a hold-out set of 179 passengers (20%, stratified):

| Metric | Value |
|---|---|
| Accuracy | 0.804 |
| Precision | 0.793 |
| Recall | 0.667 |
| F1 score | 0.724 |
| ROC AUC | 0.843 |
| 5-fold CV accuracy | 0.790 ± 0.022 |
| Baseline (always "did not survive") | 0.615 |

Strongest effects found by the model: being female and travelling first class increase survival odds, while being male, travelling third class and older age reduce them.

## Limitations

- The model only learns from 891 passengers and 7 columns, so it is a simple baseline, not a precise predictor.
- Recall (0.667) is lower than precision: the model misses about a third of the real survivors.
- Predictions describe patterns in the 1912 data and should not be used for real-world decisions.

## Data Source

`data/titanic.csv` is the public Titanic training dataset (891 rows), also available on [Kaggle](https://www.kaggle.com/c/titanic). `data/new_passengers.csv` contains fictional passengers for demonstration.

## Tech Stack

Python, pandas, NumPy, scikit-learn, joblib, pytest

## Author

**Shreya Dongare**
