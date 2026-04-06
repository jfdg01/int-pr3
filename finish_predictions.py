import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('data/training-data.csv')
df_test = pd.read_csv('data/testing-data.csv')
df['Class'] = df['Class'].str.strip()
le = LabelEncoder()
y = le.fit_transform(df['Class'])
X = df.drop(columns=['Class'])
X_test = df_test.drop(columns=['Class'], errors='ignore').reindex(columns=X.columns, fill_value=0)

high_card = ['PED_ACC', 'EVENT1', 'EVENT1_I', 'TRAF_CON', 'TRFCON_I', 'REL_JCT', 'RELJCT_I']

def target_encode_full(X_train, y, X_test, cols, smoothing=10):
    X_tr = X_train.copy()
    X_te = X_test.copy()
    y_inj = (y == le.transform(['INJ'])[0]).astype(float)
    y_fat = (y == le.transform(['FAT'])[0]).astype(float)
    gm_inj = y_inj.mean()
    gm_fat = y_fat.mean()
    for col in cols:
        agg_inj = X_train.assign(t=y_inj).groupby(col)['t'].agg(['mean', 'count'])
        sm_inj = (agg_inj['count'] * agg_inj['mean'] + smoothing * gm_inj) / (agg_inj['count'] + smoothing)
        agg_fat = X_train.assign(t=y_fat).groupby(col)['t'].agg(['mean', 'count'])
        sm_fat = (agg_fat['count'] * agg_fat['mean'] + smoothing * gm_fat) / (agg_fat['count'] + smoothing)
        X_tr[f'{col}_inj_te'] = X_train[col].map(sm_inj).fillna(gm_inj)
        X_tr[f'{col}_fat_te'] = X_train[col].map(sm_fat).fillna(gm_fat)
        X_te[f'{col}_inj_te'] = X_test[col].map(sm_inj).fillna(gm_inj)
        X_te[f'{col}_fat_te'] = X_test[col].map(sm_fat).fillna(gm_fat)
    return X_tr, X_te

X_tr_te, X_test_te = target_encode_full(X, y, X_test, high_card, smoothing=10)

models = [
    xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss', random_state=42, n_jobs=-1),
    xgb.XGBClassifier(max_depth=4, learning_rate=0.03, n_estimators=800, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss', random_state=42, n_jobs=-1),
    lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1),
    RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
    ExtraTreesClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
]

preds_proba = np.zeros((len(X_test_te), 3))
for m in models:
    m.fit(X_tr_te, y)
    preds_proba += m.predict_proba(X_test_te)
preds_proba /= len(models)

# Basic argmax submission
preds_argmax = np.argmax(preds_proba, axis=1)
preds_labels_argmax = le.inverse_transform(preds_argmax)
sub_basic = pd.DataFrame({'id': range(1, len(preds_labels_argmax) + 1), 'Class': preds_labels_argmax})
sub_basic.to_csv('data/submission.csv', index=False)

# Saving probabilities
FAT_idx = le.transform(['FAT'])[0]
INJ_idx = le.transform(['INJ'])[0]
PRO_idx = le.transform(['PRO'])[0]

df_proba = pd.DataFrame({
    'id': range(1, len(X_test_te) + 1),
    'prob_FAT': preds_proba[:, FAT_idx],
    'prob_INJ': preds_proba[:, INJ_idx],
    'prob_PRO': preds_proba[:, PRO_idx]
})
df_proba.to_csv('data/submission_proba.csv', index=False)

# Threshold-based adjusted submission (allowing FAT to be predicted)
# Argmax ignores FAT because max P(FAT) is around 0.25 < 0.33. 
# We'll use the ~top 8 (which is expected FAT fraction) and set them to FAT.
preds_adj = preds_argmax.copy()
top_8_fat_indices = np.argsort(preds_proba[:, FAT_idx])[-8:]
# Only set to FAT if probability is somewhat decent, e.g. > 0.05, which top 8 naturally are.
preds_adj[top_8_fat_indices] = FAT_idx

preds_labels_adj = le.inverse_transform(preds_adj)
sub_adj = pd.DataFrame({'id': range(1, len(preds_labels_adj) + 1), 'Class': preds_labels_adj})
sub_adj.to_csv('data/submission_adjusted.csv', index=False)

print("Saved data/submission.csv with argmax.")
print("Saved data/submission_proba.csv with soft probabilities.")
print("Saved data/submission_adjusted.csv with thresholding yielding ~8 FAT predictions based on highest prob.")
print("\\nClass distribution (Argmax):")
print(sub_basic['Class'].value_counts())
print("\\nClass distribution (Adjusted):")
print(sub_adj['Class'].value_counts())
