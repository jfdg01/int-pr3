"""
Quick experiment: try GradientBoosting, XGBoost, LightGBM vs current best (RandomForest 200)
Uses StratifiedKFold to preserve class distribution across folds.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TRAIN_FILE = os.path.join(DATA_DIR, "training-data.csv")
TEST_FILE  = os.path.join(DATA_DIR, "testing-data.csv")
RANDOM_STATE = 42
N_FOLDS = 5

df_train = pd.read_csv(TRAIN_FILE)
df_test  = pd.read_csv(TEST_FILE)

y_raw = df_train["Class"].str.strip()
X = df_train.drop(columns=["Class"])
X_test = df_test.drop(columns=["Class"], errors="ignore")

medians = X.median()
X = X.fillna(medians)
X_test = X_test.fillna(medians).reindex(columns=X.columns, fill_value=0)

le = LabelEncoder()
y = le.fit_transform(y_raw)  # XGB/LGBM need numeric labels

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

MODELS = {
    "RandomForest (200)      ": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "GradientBoosting        ": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=RANDOM_STATE),
    "XGBoost                 ": xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, use_label_encoder=False, eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=-1),
    "LightGBM                ": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
}

results = {}
for name, model in MODELS.items():
    scores = []
    for tr_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        model.fit(X_tr, y_tr)
        scores.append(accuracy_score(y_val, model.predict(X_val)))
    results[name] = (np.mean(scores), np.std(scores))
    print(f"{name}  acc = {np.mean(scores):.4f} ± {np.std(scores):.4f}")

best_name = max(results, key=lambda n: results[n][0])
print(f"\nBest: {best_name.strip()}  ({results[best_name][0]:.4f})")

# Generate submission with best model
best_model = MODELS[best_name]
best_model.fit(X, y)
preds = le.inverse_transform(best_model.predict(X_test))

submission = pd.DataFrame({"id": range(1, len(preds) + 1), "Class": preds})
submission.to_csv(os.path.join(DATA_DIR, "submission.csv"), index=False)
print(f"Submission saved ({len(submission)} rows)")
