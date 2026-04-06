import pandas as pd
import numpy as np
import optuna
import catboost as cb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
df = pd.read_csv('data/training-data.csv')
df_test = pd.read_csv('data/testing-data.csv')
df['Class'] = df['Class'].str.strip()

le = LabelEncoder()
y = le.fit_transform(df['Class'])

# Function to add engineered features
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

# Identify categorical features
# We treat features with a small number of unique values or explicit category lists as categorical
cat_features = [col for col in X.columns if X[col].nunique() < 150]

# CatBoost requires categories to be string or int.
for col in cat_features:
    X[col] = X[col].astype(str)
    X_test[col] = X_test[col].astype(str)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def objective(trial):
    params = {
        'iterations': trial.suggest_int('iterations', 500, 1500),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'depth': trial.suggest_int('depth', 3, 8),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-1, 10.0, log=True),
        'random_strength': trial.suggest_float('random_strength', 0.0, 1.0),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
        'loss_function': 'MultiClass',
        'eval_metric': 'Accuracy',
        'verbose': False,
        'random_seed': 42
    }

    scores = []
    
    for tr, val in skf.split(X, y):
        X_tr, y_tr = X.iloc[tr], y[tr]
        X_val, y_val = X.iloc[val], y[val]
        
        model = cb.CatBoostClassifier(**params)
        model.fit(
            X_tr, y_tr,
            cat_features=cat_features,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            verbose=False
        )
        
        preds = model.predict(X_val)
        scores.append(accuracy_score(y_val, preds))
        
    return np.mean(scores)

print("Starting Optuna search...")
study = optuna.create_study(direction="maximize")
# Run for 20 trials given typical compute limits
study.optimize(objective, n_trials=30, timeout=240)

print("Best Trial:")
print(study.best_trial.value)
print("Best Params:")
print(study.best_params)

# Train best model on full data and generate submission
print("\nTraining final model on full dataset...")
best_params = study.best_params
best_params.update({
    'loss_function': 'MultiClass',
    'verbose': 100,
    'random_seed': 42
})

final_model = cb.CatBoostClassifier(**best_params)
final_model.fit(X, y, cat_features=cat_features)

preds_test = final_model.predict(X_test).ravel()
preds_labels = le.inverse_transform(preds_test)

sub = pd.DataFrame({'id': range(1, len(preds_labels) + 1), 'Class': preds_labels})
sub.to_csv('data/submission_v2.csv', index=False)
print("Saved data/submission_v2.csv")

print("\nFinal Class Distribution:")
print(sub['Class'].value_counts())
