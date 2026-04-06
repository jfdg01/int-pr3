import pandas as pd
import numpy as np
from autogluon.tabular import TabularPredictor
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
df = pd.read_csv('data/training-data.csv')
df_test = pd.read_csv('data/testing-data.csv')
df['Class'] = df['Class'].str.strip()

# Feature Engineering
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


train_data = make_features(df)
test_data = make_features(df_test)

if 'Class' in test_data.columns:
    test_data = test_data.drop(columns=['Class'])

print("Starting AutoGluon Fit...")
# best_quality preset handles stacking, bagging, and exhaustive search
# time_limit is in seconds.
predictor = TabularPredictor(label='Class', eval_metric='accuracy').fit(
    train_data=train_data,
    presets='best_quality',
    time_limit=480, 
    verbosity=2
)

print("\\nModel Leaderboard:")
print(predictor.leaderboard())

print("\\nMaking predictions on test dataset...")
preds = predictor.predict(test_data)

sub = pd.DataFrame({'id': range(1, len(preds) + 1), 'Class': preds.values})
sub.to_csv('data/submission_v4.csv', index=False)
print("Saved data/submission_v4.csv")

print("\\nFinal Class Distribution:")
print(sub['Class'].value_counts())
