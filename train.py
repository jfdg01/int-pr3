"""
Classification experiment for traffic accident severity prediction.
Adapted from karpathy/autoresearch for tabular ML.

The agent modifies this file to experiment with preprocessing, classifiers,
and hyperparameters. The goal is to maximize val_accuracy.

Usage: uv run train.py
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Fixed paths and constants (do not modify)
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TRAIN_FILE = os.path.join(DATA_DIR, "Accidentes22_trn.csv")
TEST_FILE = os.path.join(DATA_DIR, "Accidentes22_tst.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "submission.csv")
TARGET_COL = "Class"
N_FOLDS = 5
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Preprocessing  — agent modifies this section
# ---------------------------------------------------------------------------

def add_cyclical(df, col, period):
    df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / period)
    df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / period)
    return df.drop(columns=[col])


def preprocess(df_train, df_test):
    """
    Preprocess training and test data.
    Returns X (train features), y (train labels), X_test (test features).
    """
    y = df_train[TARGET_COL].str.strip()
    X = df_train.drop(columns=[TARGET_COL])
    X_test = df_test.drop(columns=[TARGET_COL])

    # Fill missing values with -1 sentinel (trees can split on 'missing' directly)
    X = X.fillna(-1)
    X_test = X_test.fillna(-1)

    # Cyclical encoding for time features
    X = add_cyclical(X, "MONTH", 12)
    X_test = add_cyclical(X_test, "MONTH", 12)
    X = add_cyclical(X, "HOUR_I", 24)
    X_test = add_cyclical(X_test, "HOUR_I", 24)

    # Feature engineering: binary flags
    X["REGION_SOUTH"] = (X["REGION"] == 3).astype(int)
    X_test["REGION_SOUTH"] = (X_test["REGION"] == 3).astype(int)

    X["SPEED_55_PLUS"] = (X["SPD_LIM"] >= 55).astype(int)
    X_test["SPEED_55_PLUS"] = (X_test["SPD_LIM"] >= 55).astype(int)

    # Feature engineering: binary flags
    X["PED_INVOLVED"] = (X["NON_INVL"] > 0).astype(int)
    X_test["PED_INVOLVED"] = (X_test["NON_INVL"] > 0).astype(int)

    X["ALCOHOL_FLAG"] = (X["ALCOHOL"] == 1).astype(int)
    X_test["ALCOHOL_FLAG"] = (X_test["ALCOHOL"] == 1).astype(int)

    X["IS_WEEKEND"] = X["WEEKDAY"].isin([1, 7]).astype(int)
    X_test["IS_WEEKEND"] = X_test["WEEKDAY"].isin([1, 7]).astype(int)

    X_test = X_test.reindex(columns=X.columns, fill_value=0)

    return X, y, X_test


# ---------------------------------------------------------------------------
# Model  — agent modifies this section
# ---------------------------------------------------------------------------

def get_model():
    """Return the classifier to evaluate."""
    return ExtraTreesClassifier(n_estimators=1000, max_features="log2", min_samples_split=20, random_state=0, n_jobs=-1)


# ---------------------------------------------------------------------------
# Evaluation loop — do not modify
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()

    df_train = pd.read_csv(TRAIN_FILE)
    df_test = pd.read_csv(TEST_FILE)

    X, y, X_test = preprocess(df_train, df_test)

    kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = get_model()
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        fold_scores.append(acc)
        print(f"fold {fold + 1}: {acc:.6f}")

    val_accuracy = np.mean(fold_scores)
    val_std = np.std(fold_scores)

    # Train final model on full training data and predict test set
    final_model = get_model()
    final_model.fit(X, y)
    test_preds = final_model.predict(X_test)

    # Save submission in Kaggle format
    submission = pd.DataFrame({
        "id": range(1, len(test_preds) + 1),
        "Class": test_preds,
    })
    submission.to_csv(OUTPUT_FILE, index=False)

    t_end = time.time()
    total_seconds = t_end - t_start
    model_name = type(get_model()).__name__

    print("---")
    print(f"val_accuracy:    {val_accuracy:.6f}")
    print(f"val_std:         {val_std:.6f}")
    print(f"total_seconds:   {total_seconds:.1f}")
    print(f"model:           {model_name}")
    print(f"n_features:      {X.shape[1]}")
    print(f"n_train:         {X.shape[0]}")
    print(f"n_test:          {X_test.shape[0]}")


if __name__ == "__main__":
    main()
