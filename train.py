"""
Práctica 3 - Clasificación sobre Accidentes de Tráfico
3 modelos: DecisionTree, RandomForest, KNeighbors
5-fold cross-validation + generación de submission.csv
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TRAIN_FILE = os.path.join(DATA_DIR, "training-data.csv")
TEST_FILE  = os.path.join(DATA_DIR, "testing-data.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "submission.csv")
TARGET_COL = "Class"
N_FOLDS = 5
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess(df_train, df_test):
    y = df_train[TARGET_COL].str.strip()
    X = df_train.drop(columns=[TARGET_COL])
    X_test = df_test.drop(columns=[TARGET_COL], errors="ignore")

    # Fill missing values with median
    for col in X.columns:
        median = X[col].median()
        X[col] = X[col].fillna(median)
        X_test[col] = X_test[col].fillna(median)

    X_test = X_test.reindex(columns=X.columns, fill_value=0)
    return X, y, X_test


# ---------------------------------------------------------------------------
# Models to compare
# ---------------------------------------------------------------------------

MODELS = {
    "DecisionTree (default)": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "DecisionTree (max_depth=10)": DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE),
    "RandomForest (100 trees)": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    "RandomForest (200 trees)": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "KNeighbors (k=5)": KNeighborsClassifier(n_neighbors=5),
    "KNeighbors (k=11)": KNeighborsClassifier(n_neighbors=11),
}

# KNN needs scaled features
KNN_SCALE = {"KNeighbors (k=5)", "KNeighbors (k=11)"}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    df_train = pd.read_csv(TRAIN_FILE)
    df_test  = pd.read_csv(TEST_FILE)

    print(f"Train shape: {df_train.shape}  |  Test shape: {df_test.shape}")
    print(f"Class distribution:\n{df_train[TARGET_COL].value_counts()}\n")

    X, y, X_test = preprocess(df_train, df_test)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    results = {}

    for name, model in MODELS.items():
        fold_scores = []
        for train_idx, val_idx in kf.split(X, y):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            if name in KNN_SCALE:
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_tr)
                X_val = scaler.transform(X_val)

            model.fit(X_tr, y_tr)
            fold_scores.append(accuracy_score(y_val, model.predict(X_val)))

        mean_acc = np.mean(fold_scores)
        std_acc  = np.std(fold_scores)
        results[name] = mean_acc
        print(f"{name:<35} acc={mean_acc:.4f} ± {std_acc:.4f}")

    # Best model
    best_name = max(results, key=results.get)
    print(f"\nBest model: {best_name}  ({results[best_name]:.4f})")

    # Retrain best on full training set and generate submission
    best_model = MODELS[best_name]
    X_tr_full = X
    if best_name in KNN_SCALE:
        scaler = StandardScaler()
        X_tr_full = scaler.fit_transform(X)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_test_scaled = X_test

    best_model.fit(X_tr_full, y)
    preds = best_model.predict(X_test_scaled)

    submission = pd.DataFrame({"id": range(1, len(preds) + 1), "Class": preds})
    submission.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSubmission saved to {OUTPUT_FILE}  ({len(submission)} rows)")


if __name__ == "__main__":
    main()
