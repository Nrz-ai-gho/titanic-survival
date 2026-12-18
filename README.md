# Titanic Survival Prediction

A beginner machine learning project: binary classification on the Titanic dataset (Kaggle).
Goal: go from raw data to an honest model evaluation using cross-validation.

## What I did

1. **Data exploration**: `info()`, `isna().sum()`, duplicate check.
2. **Missing values**
   - `Age`: filled with the median of each (`Pclass`, `Sex`) group.
   - `Cabin`: too many missing values (687 of 891), replaced with a binary `Has_Cabin` feature.
   - `Embarked`: 2 missing values filled with the most frequent port.
3. **Encoding**: `Sex` mapped to 0/1, `Embarked` one-hot encoded (`get_dummies`, `drop_first=True`).
4. **Feature selection**: dropped `PassengerId`, `Name` and `Ticket`.
5. **Model**: `StandardScaler` + `LogisticRegression` in a single `Pipeline`.
6. **Evaluation**: 5-fold `StratifiedKFold`, metrics: accuracy, precision, recall, F1.

## Results

Mean over 5 folds (± standard deviation).

| Metric | Score |
|---|---|
| Accuracy | 0.81 ± 0.03 |
| Precision | 0.77 ± 0.03 |
| Recall | 0.71 ± 0.06 |
| F1 | 0.74 ± 0.04 |

For comparison, always predicting "did not survive" gives about 0.62 accuracy.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas scikit-learn
python titanic.ipynb
```

`Titanic-Dataset.csv` must be in the same folder as the script.

## Limitations and next steps

- `Age` medians are computed on the whole dataset before cross-validation, which causes a small data leak. A cleaner approach is to impute inside the `Pipeline` with `SimpleImputer`.
- Recall (0.71) is the weakest metric: the model misses some survivors. Next I want to try `class_weight="balanced"`.
- A passenger's title (Mr, Mrs, Miss, Master) can be extracted from `Name` and is known to be a strong feature for this task.
- Try other models: random forest, gradient boosting.

## Project structure

```
.
├── titanic.ipynb         # notebook with the preprocessing, model, and cross-validation
├── Titanic-Dataset.csv   # dataset
├── .gitignore
└── README.md
```
