import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
df = pd.read_csv('data/training-data.csv')
df_test = pd.read_csv('data/testing-data.csv')
df['Class'] = df['Class'].str.strip()

le = LabelEncoder()
y = le.fit_transform(df['Class'])

def make_features(X):
    X = X.copy()
    X['HAS_PED'] = (X['PED_ACC'] > 0).astype(int)
    X['HAS_NON_MOTOR'] = (X['NON_INVL'] > 0).astype(int)
    X['ALCOHOL_YES'] = (X['ALCHL_I'] == 1).astype(int)
    X['HIGH_SPEED'] = (X['SPDLIM_H'] >= 55).astype(int)
    X['IS_DARK'] = X['LGTCON_I'].isin([2, 3]).astype(int)
    X['BAD_WEATHER'] = (X['WEATHR_I'] > 1).astype(int)
    X['BAD_SURFACE'] = (X['SURCON_I'] > 1).astype(int)
    X['MULTI_VEH'] = (X['VEH_INVL'] > 1).astype(int)
    X['SINGLE_VEH'] = (X['VEH_INVL'] == 1).astype(int)
    X['NIGHT_HOUR'] = X['HOUR_I'].isin([22,23,0,1,2,3,4,5]).astype(int)
    X['RUSH_HOUR'] = X['HOUR_I'].isin([7,8,9,16,17,18]).astype(int)
    X['WEEKEND'] = X['WKDY_I'].isin([1, 7]).astype(int)
    X['ROLLOVER'] = (X['EVENT1_I'] == 1).astype(int)
    X['PED_CYCLE_EVENT'] = X['EVENT1_I'].isin([21, 22]).astype(int)
    X['AT_INTERSECTION'] = X['RELJCT_I'].isin([1, 2, 11, 12]).astype(int)
    X['SPD_UNKNOWN'] = (X['SPD_LIM'] == 99).astype(int)
    X['IS_CURVE'] = (X['ALIGN_I'] == 2).astype(int)
    X['IS_GRADE'] = X['PROFIL_I'].isin([2, 3]).astype(int)
    X['SPD_BUCKET'] = pd.cut(X['SPDLIM_H'], bins=[-1,25,35,45,55,65,999], labels=[0,1,2,3,4,5]).astype(int)
    return X

X_raw = df.drop(columns=['Class'])
X_test_raw = df_test.drop(columns=['Class'], errors='ignore').reindex(columns=X_raw.columns, fill_value=0)

X = make_features(X_raw)
X_test = make_features(X_test_raw)

cat_features = [col for col in X.columns if X[col].nunique() < 150]

# Fix Categorical Types across train and test for XGBoost/LightGBM compatibility
for col in cat_features:
    X[col] = X[col].astype(str)
    X_test[col] = X_test[col].astype(str)
    all_cats = list(set(X[col].unique().tolist() + X_test[col].unique().tolist()))
    cat_type = pd.CategoricalDtype(categories=all_cats, ordered=False)
    X[col] = X[col].astype(cat_type)
    X_test[col] = X_test[col].astype(cat_type)

print("Performing Pseudo-Labeling...")
df_proba = pd.read_csv('data/submission_proba.csv')
conf_mask = (df_proba[['prob_FAT', 'prob_INJ', 'prob_PRO']].max(axis=1) > 0.95)
confident_indices = df_proba.index[conf_mask]
print(f"Found {len(confident_indices)} highly confident predictions from Test Set.")

preds_test_confident = df_proba.iloc[confident_indices][['prob_FAT', 'prob_INJ', 'prob_PRO']].values.argmax(axis=1)

X_pseudo = X_test.iloc[confident_indices].reset_index(drop=True)
y_pseudo = preds_test_confident

X_combined = pd.concat([X, X_pseudo], ignore_index=True)
y_combined = np.concatenate([y, y_pseudo])

# Note: concat recreates series without explicit Categorical Dtype sometimes if index gets weird
# Re-apply the unified categorical type to combined set just to be absolutely sure
for col in cat_features:
    all_cats = list(set(X_combined[col].unique().tolist() + X_test[col].unique().tolist()))
    cat_type = pd.CategoricalDtype(categories=all_cats, ordered=False)
    X_combined[col] = X_combined[col].astype(cat_type)
    X_test[col] = X_test[col].astype(cat_type)

print(f"New training dataset size: {len(X_combined)} (original: {len(X)})")

# MANUAL STACKING CV
print("Building Custom Stacking Ensemble...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

meta_X = np.zeros((len(X_combined), 9)) # 3 models * 3 classes
meta_X_test = np.zeros((len(X_test), 9)) # 3 models * 3 classes accumulated

cat_features_list = list(cat_features)

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_combined, y_combined)):
    print(f"--- Fold {fold+1} ---")
    X_tr_fold = X_combined.iloc[tr_idx]
    y_tr_fold = y_combined[tr_idx]
    X_val_fold = X_combined.iloc[val_idx]

    # Models
    xgb_model = xgb.XGBClassifier(
        max_depth=4, learning_rate=0.03, n_estimators=600, 
        subsample=0.8, colsample_bytree=0.8, enable_categorical=True, 
        tree_method='hist', random_state=42+fold, n_jobs=-1
    )
    lgb_model = lgb.LGBMClassifier(
        num_leaves=31, max_depth=4, learning_rate=0.03, n_estimators=600,
        subsample=0.8, colsample_bytree=0.8, random_state=42+fold, n_jobs=-1, verbose=-1,
        force_col_wise=True
    )
    cb_model = cb.CatBoostClassifier(
        iterations=800, learning_rate=0.05, depth=5,
        verbose=False, random_seed=42+fold
    )

    print("  Training XGBoost...")
    xgb_model.fit(X_tr_fold, y_tr_fold)
    meta_X[val_idx, 0:3] = xgb_model.predict_proba(X_val_fold)
    meta_X_test[:, 0:3] += xgb_model.predict_proba(X_test) / 5.0
    
    print("  Training LightGBM...")
    lgb_model.fit(X_tr_fold, y_tr_fold)
    meta_X[val_idx, 3:6] = lgb_model.predict_proba(X_val_fold)
    meta_X_test[:, 3:6] += lgb_model.predict_proba(X_test) / 5.0
    
    print("  Training CatBoost...")
    cb_model.fit(X_tr_fold, y_tr_fold, cat_features=cat_features_list)
    meta_X[val_idx, 6:9] = cb_model.predict_proba(X_val_fold)
    meta_X_test[:, 6:9] += cb_model.predict_proba(X_test) / 5.0

print("Training Meta-Learner...")
meta_model = LogisticRegression(max_iter=1000)
meta_scores = []
meta_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
for tr_m_idx, val_m_idx in meta_skf.split(meta_X, y_combined):
    meta_model.fit(meta_X[tr_m_idx], y_combined[tr_m_idx])
    meta_scores.append(accuracy_score(y_combined[val_m_idx], meta_model.predict(meta_X[val_m_idx])))
print(f"Meta-Learner CV Estimation Score: {np.mean(meta_scores):.5f}")

meta_model.fit(meta_X, y_combined)
final_preds = meta_model.predict(meta_X_test)

preds_labels = le.inverse_transform(final_preds)
sub = pd.DataFrame({'id': range(1, len(preds_labels) + 1), 'Class': preds_labels})
sub.to_csv('data/submission_v3.csv', index=False)
print("Saved data/submission_v3.csv")
print("\\nFinal Class Distribution:")
print(sub['Class'].value_counts())
