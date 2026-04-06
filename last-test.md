Here's the last tests, but I don't know if Claude got to write the outputs down, please do so:

```
╭─── Claude Code v2.1.92 ────────────────────────────────────────────────────────────────────────────────────────────────╮
│                                                    │ Tips for getting started                                          │
│                 Welcome back Javi!                 │ Run /init to create a CLAUDE.md file with instructions for Claude │
│                                                    │ ───────────────────────────────────────────────────────────────── │
│                       ▐▛███▜▌                      │ Recent activity                                                   │
│                      ▝▜█████▛▘                     │ No recent activity                                                │
│                        ▘▘ ▝▝                       │                                                                   │
│   Opus 4.6 with max effort · Claude Pro ·          │                                                                   │
│   javier.fco.dibo.gomez@gmail.com's Organization   │                                                                   │
│             ~/Proyects/python/int-pr3              │                                                                   │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

  ✻ Voice mode is now available · /voice to enable
─────────────────────────────────────────────────────────────────────────── ctrl+e to show 143 previous messages ────────────────────────────────────────────────────────────────────────────

● Bash(python3 -c "
      import pandas as pd, numpy as np
      from sklearn.model_selection import StratifiedKFold
      from sklearn.preprocessing import LabelEncoder
      from sklearn.metrics import accuracy_score
      from sklearn.ensemble import RandomForestClassifier, VotingClassifier
      import xgboost as xgb
      import lightgbm as lgb

      df = pd.read_csv('data/training-data.csv')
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

      X = make_features(df.drop(columns=['Class']))
      skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

      # Ensemble: soft voting on probability predictions
      print('=== ENSEMBLE EXPERIMENTS ===')

      # Multi-seed XGB averaging
      print('\\nMulti-seed XGB averaging:')
      seeds = [42, 123, 456, 789, 1234]
      all_fold_scores = []
      for tr, val in skf.split(X, y):
          preds_proba = np.zeros((len(val), 3))
          for seed in seeds:
              m = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                     subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                     reg_alpha=0.1, reg_lambda=1.0,
                                     eval_metric='mlogloss', random_state=seed, n_jobs=-1)
              m.fit(X.iloc[tr], y[tr])
              preds_proba += m.predict_proba(X.iloc[val])
          preds = np.argmax(preds_proba, axis=1)
          all_fold_scores.append(accuracy_score(y[val], preds))
      print(f'  5-seed XGB avg: {np.mean(all_fold_scores):.4f} ± {np.std(all_fold_scores):.4f}')

      # XGB + LGBM + RF soft voting
      print('\\nXGB + LGBM + RF soft voting:')
      all_fold_scores2 = []
      for tr, val in skf.split(X, y):
          preds_proba = np.zeros((len(val), 3))

          m1 = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                   subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                   reg_alpha=0.1, reg_lambda=1.0,
                                   eval_metric='mlogloss', random_state=42, n_jobs=-1)
          m1.fit(X.iloc[tr], y[tr])
          preds_proba += m1.predict_proba(X.iloc[val]) * 2  # weight XGB more

          m2 = lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500,
                                    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                    random_state=42, n_jobs=-1, verbose=-1)
          m2.fit(X.iloc[tr], y[tr])
          preds_proba += m2.predict_proba(X.iloc[val]) * 1

          m3 = RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1)
          m3.fit(X.iloc[tr], y[tr])
          preds_proba += m3.predict_proba(X.iloc[val]) * 1

          preds = np.argmax(preds_proba, axis=1)
          all_fold_scores2.append(accuracy_score(y[val], preds))
      print(f'  XGB*2 + LGBM + RF: {np.mean(all_fold_scores2):.4f} ± {np.std(all_fold_scores2):.4f}')

      # Try equal weights
      all_fold_scores3 = []
      for tr, val in skf.split(X, y):
          preds_proba = np.zeros((len(val), 3))

          m1 = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                   subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                   reg_alpha=0.1, reg_lambda=1.0,
                                   eval_metric='mlogloss', random_state=42, n_jobs=-1)
          m1.fit(X.iloc[tr], y[tr])
          preds_proba += m1.predict_proba(X.iloc[val])

          m2 = lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500,
                                    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                    random_state=42, n_jobs=-1, verbose=-1)
          m2.fit(X.iloc[tr], y[tr])
          preds_proba += m2.predict_proba(X.iloc[val])

          m3 = RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1)
          m3.fit(X.iloc[tr], y[tr])
          preds_proba += m3.predict_proba(X.iloc[val])

          preds = np.argmax(preds_proba, axis=1)
          all_fold_scores3.append(accuracy_score(y[val], preds))
      print(f'  XGB + LGBM + RF (equal): {np.mean(all_fold_scores3):.4f} ± {np.std(all_fold_scores3):.4f}')

      # Multi-seed XGB + multi-seed LGBM
      print('\\nMulti-seed XGB+LGBM:')
      all_fold_scores4 = []
      for tr, val in skf.split(X, y):
          preds_proba = np.zeros((len(val), 3))
          for seed in seeds:
              m = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                     subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                     reg_alpha=0.1, reg_lambda=1.0,
                                     eval_metric='mlogloss', random_state=seed, n_jobs=-1)
              m.fit(X.iloc[tr], y[tr])
              preds_proba += m.predict_proba(X.iloc[val])

              m2 = lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500,
                                        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                        random_state=seed, n_jobs=-1, verbose=-1)
              m2.fit(X.iloc[tr], y[tr])
              preds_proba += m2.predict_proba(X.iloc[val])
          preds = np.argmax(preds_proba, axis=1)
          all_fold_scores4.append(accuracy_score(y[val], preds))
      print(f'  5-seed XGB + 5-seed LGBM: {np.mean(all_fold_scores4):.4f} ± {np.std(all_fold_scores4):.4f}')
      " 2>&1
      )
  ⎿  === ENSEMBLE EXPERIMENTS ===

     Multi-seed XGB averaging:
       5-seed XGB avg: 0.6200 ± 0.0078

     XGB + LGBM + RF soft voting:
       XGB*2 + LGBM + RF: 0.6222 ± 0.0102
       XGB + LGBM + RF (equal): 0.6238 ± 0.0082

     Multi-seed XGB+LGBM:
       5-seed XGB + 5-seed LGBM: 0.6229 ± 0.0059
  ⎿  (timeout 10m)

● Bash(python3 -c "
      import pandas as pd, numpy as np
      from sklearn.model_selection import StratifiedKFold
      from sklearn.preprocessing import LabelEncoder
      from sklearn.metrics import accuracy_score
      from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
      import xgboost as xgb
      import lightgbm as lgb

      df = pd.read_csv('data/training-data.csv')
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

      X = make_features(df.drop(columns=['Class']))
      X_raw = df.drop(columns=['Class'])

      skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

      # Compare raw vs engineered for ensemble
      print('=== RAW vs ENGINEERED FEATURES in ENSEMBLE ===')
      for feat_name, feat_X in [('raw', X_raw), ('engineered', X)]:
          scores = []
          for tr, val in skf.split(feat_X, y):
              preds_proba = np.zeros((len(val), 3))

              m1 = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                       subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                       reg_alpha=0.1, reg_lambda=1.0,
                                       eval_metric='mlogloss', random_state=42, n_jobs=-1)
              m1.fit(feat_X.iloc[tr], y[tr])
              preds_proba += m1.predict_proba(feat_X.iloc[val])

              m2 = lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500,
                                        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                        random_state=42, n_jobs=-1, verbose=-1)
              m2.fit(feat_X.iloc[tr], y[tr])
              preds_proba += m2.predict_proba(feat_X.iloc[val])

              m3 = RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1)
              m3.fit(feat_X.iloc[tr], y[tr])
              preds_proba += m3.predict_proba(feat_X.iloc[val])

              preds = np.argmax(preds_proba, axis=1)
              scores.append(accuracy_score(y[val], preds))
          print(f'  {feat_name}: {np.mean(scores):.4f} ± {np.std(scores):.4f}')

      # Try adding ExtraTrees and GradientBoosting to ensemble
      print()
      print('=== BIGGER ENSEMBLE ===')
      for feat_name, feat_X in [('raw', X_raw), ('engineered', X)]:
          scores = []
          for tr, val in skf.split(feat_X, y):
              preds_proba = np.zeros((len(val), 3))

              models = [
                  xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                     subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                     reg_alpha=0.1, reg_lambda=1.0,
                                     eval_metric='mlogloss', random_state=42, n_jobs=-1),
                  xgb.XGBClassifier(max_depth=4, learning_rate=0.03, n_estimators=800,
                                     subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                     reg_alpha=0.1, reg_lambda=1.0,
                                     eval_metric='mlogloss', random_state=42, n_jobs=-1),
                  lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500,
                                      subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                      random_state=42, n_jobs=-1, verbose=-1),
                  RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
                  ExtraTreesClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
              ]
              for m in models:
                  m.fit(feat_X.iloc[tr], y[tr])
                  preds_proba += m.predict_proba(feat_X.iloc[val])

              preds = np.argmax(preds_proba, axis=1)
              scores.append(accuracy_score(y[val], preds))
          print(f'  5-model {feat_name}: {np.mean(scores):.4f} ± {np.std(scores):.4f}')

      # Try 10-fold CV to get more stable estimate
      print()
      print('=== 10-FOLD CV for best config ===')
      skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
      scores = []
      for tr, val in skf10.split(X, y):
          preds_proba = np.zeros((len(val), 3))
          m1 = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                   subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                   reg_alpha=0.1, reg_lambda=1.0,
                                   eval_metric='mlogloss', random_state=42, n_jobs=-1)
          m1.fit(X.iloc[tr], y[tr])
          preds_proba += m1.predict_proba(X.iloc[val])
          m2 = lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500,
                                    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                    random_state=42, n_jobs=-1, verbose=-1)
          m2.fit(X.iloc[tr], y[tr])
          preds_proba += m2.predict_proba(X.iloc[val])
          m3 = RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1)
          m3.fit(X.iloc[tr], y[tr])
          preds_proba += m3.predict_proba(X.iloc[val])
          preds = np.argmax(preds_proba, axis=1)
          scores.append(accuracy_score(y[val], preds))
      print(f'  3-model ensemble 10-fold: {np.mean(scores):.4f} ± {np.std(scores):.4f}')
      " 2>&1
      )
  ⎿  === RAW vs ENGINEERED FEATURES in ENSEMBLE ===
       raw: 0.6222 ± 0.0099
       engineered: 0.6238 ± 0.0082

     === BIGGER ENSEMBLE ===
       5-model raw: 0.6247 ± 0.0114
       5-model engineered: 0.6238 ± 0.0128

     === 10-FOLD CV for best config ===
       3-model ensemble 10-fold: 0.6153 ± 0.0226
  ⎿  (timeout 10m)

● Bash(python3 -c "
      import pandas as pd, numpy as np
      from sklearn.model_selection import StratifiedKFold
      from sklearn.preprocessing import LabelEncoder
      from sklearn.metrics import accuracy_score
      from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
      import xgboost as xgb
      import lightgbm as lgb

      df = pd.read_csv('data/training-data.csv')
      df['Class'] = df['Class'].str.strip()
      le = LabelEncoder()
      y = le.fit_transform(df['Class'])
      X = df.drop(columns=['Class'])

      skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

      # Target encoding for high-cardinality features
      high_card = ['PED_ACC', 'EVENT1', 'EVENT1_I', 'TRAF_CON', 'TRFCON_I', 'REL_JCT', 'RELJCT_I']

      # Out-of-fold target encoding: probability of being INJ (the main distinction from PRO)
      def target_encode_oof(X, y, cols, skf):
          X_enc = X.copy()
          y_inj = (y == le.transform(['INJ'])[0]).astype(float)
          y_fat = (y == le.transform(['FAT'])[0]).astype(float)

          for col in cols:
              X_enc[f'{col}_inj_te'] = 0.0
              X_enc[f'{col}_fat_te'] = 0.0
              for tr_idx, val_idx in skf.split(X, y):
                  # Calculate mean target for each value in training fold
                  train_mapping_inj = X.iloc[tr_idx].assign(t=y_inj[tr_idx]).groupby(col)['t'].mean()
                  train_mapping_fat = X.iloc[tr_idx].assign(t=y_fat[tr_idx]).groupby(col)['t'].mean()
                  global_mean_inj = y_inj[tr_idx].mean()
                  global_mean_fat = y_fat[tr_idx].mean()
                  X_enc.loc[X_enc.index[val_idx], f'{col}_inj_te'] = X.iloc[val_idx][col].map(train_mapping_inj).fillna(global_mean_inj)
                  X_enc.loc[X_enc.index[val_idx], f'{col}_fat_te'] = X.iloc[val_idx][col].map(train_mapping_fat).fillna(global_mean_fat)
          return X_enc

      X_te = target_encode_oof(X, y, high_card, skf)

      print('=== TARGET ENCODING EXPERIMENTS ===')
      # Single XGB with target encoding
      scores_te = []
      for tr, val in skf.split(X_te, y):
          m = xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                 subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                 reg_alpha=0.1, reg_lambda=1.0,
                                 eval_metric='mlogloss', random_state=42, n_jobs=-1)
          m.fit(X_te.iloc[tr], y[tr])
          scores_te.append(accuracy_score(y[val], m.predict(X_te.iloc[val])))
      print(f'XGB + target encoding: {np.mean(scores_te):.4f} ± {np.std(scores_te):.4f}')

      # Ensemble with target encoding
      scores_ens_te = []
      for tr, val in skf.split(X_te, y):
          preds_proba = np.zeros((len(val), 3))
          models = [
              xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                 subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                 reg_alpha=0.1, reg_lambda=1.0,
                                 eval_metric='mlogloss', random_state=42, n_jobs=-1),
              xgb.XGBClassifier(max_depth=4, learning_rate=0.03, n_estimators=800,
                                 subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                 reg_alpha=0.1, reg_lambda=1.0,
                                 eval_metric='mlogloss', random_state=42, n_jobs=-1),
              lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500,
                                  subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                  random_state=42, n_jobs=-1, verbose=-1),
              RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
              ExtraTreesClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
          ]
          for m in models:
              m.fit(X_te.iloc[tr], y[tr])
              preds_proba += m.predict_proba(X_te.iloc[val])
          preds = np.argmax(preds_proba, axis=1)
          scores_ens_te.append(accuracy_score(y[val], preds))
      print(f'5-model ensemble + TE: {np.mean(scores_ens_te):.4f} ± {np.std(scores_ens_te):.4f}')

      # Frequency encoding (count of each category)
      def freq_encode(X, cols):
          X_enc = X.copy()
          for col in cols:
              counts = X[col].value_counts()
              X_enc[f'{col}_freq'] = X[col].map(counts)
          return X_enc

      X_fe = freq_encode(X, high_card)

      scores_fe = []
      for tr, val in skf.split(X_fe, y):
          preds_proba = np.zeros((len(val), 3))
          models = [
              xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                 subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                 reg_alpha=0.1, reg_lambda=1.0,
                                 eval_metric='mlogloss', random_state=42, n_jobs=-1),
              xgb.XGBClassifier(max_depth=4, learning_rate=0.03, n_estimators=800,
                                 subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                 reg_alpha=0.1, reg_lambda=1.0,
                                 eval_metric='mlogloss', random_state=42, n_jobs=-1),
              lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500,
                                  subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                  random_state=42, n_jobs=-1, verbose=-1),
              RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
              ExtraTreesClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
          ]
          for m in models:
              m.fit(X_fe.iloc[tr], y[tr])
              preds_proba += m.predict_proba(X_fe.iloc[val])
          preds = np.argmax(preds_proba, axis=1)
          scores_fe.append(accuracy_score(y[val], preds))
      print(f'5-model ensemble + freq enc: {np.mean(scores_fe):.4f} ± {np.std(scores_fe):.4f}')
      " 2>&1
      )
  ⎿  === TARGET ENCODING EXPERIMENTS ===
     XGB + target encoding: 0.6233 ± 0.0151
     5-model ensemble + TE: 0.6305 ± 0.0112
     5-model ensemble + freq enc: 0.6206 ± 0.0104
  ⎿  (timeout 10m)

                                                                                                                                                             04:31 PM claude-opus-4-6
● 0.6305 with target encoding ensemble - very close to the leader's 0.6321. Let me push further.

● Bash(python3 -c "
      import pandas as pd, numpy as np
      from sklearn.model_selection import StratifiedKFold
      from sklearn.preprocessing import LabelEncoder
      from sklearn.metrics import accuracy_score
      from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
      import xgboost as xgb
      import lightgbm as lgb

      df = pd.read_csv('data/training-data.csv')
      df['Class'] = df['Class'].str.strip()
      le = LabelEncoder()
      y = le.fit_transform(df['Class'])
      X = df.drop(columns=['Class'])

      skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
      high_card = ['PED_ACC', 'EVENT1', 'EVENT1_I', 'TRAF_CON', 'TRFCON_I', 'REL_JCT', 'RELJCT_I']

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

      def target_encode_oof(X, y, cols, skf, smoothing=10):
          X_enc = X.copy()
          y_inj = (y == le.transform(['INJ'])[0]).astype(float)
          y_fat = (y == le.transform(['FAT'])[0]).astype(float)

          for col in cols:
              X_enc[f'{col}_inj_te'] = 0.0
              X_enc[f'{col}_fat_te'] = 0.0
              for tr_idx, val_idx in skf.split(X, y):
                  tr_data = X.iloc[tr_idx]
                  global_mean_inj = y_inj[tr_idx].mean()
                  global_mean_fat = y_fat[tr_idx].mean()

                  # Smoothed target encoding
                  agg_inj = tr_data.assign(t=y_inj[tr_idx]).groupby(col)['t'].agg(['mean', 'count'])
                  smoothed_inj = (agg_inj['count'] * agg_inj['mean'] + smoothing * global_mean_inj) / (agg_inj['count'] + smoothing)
                  agg_fat = tr_data.assign(t=y_fat[tr_idx]).groupby(col)['t'].agg(['mean', 'count'])
                  smoothed_fat = (agg_fat['count'] * agg_fat['mean'] + smoothing * global_mean_fat) / (agg_fat['count'] + smoothing)

                  X_enc.loc[X_enc.index[val_idx], f'{col}_inj_te'] = X.iloc[val_idx][col].map(smoothed_inj).fillna(global_mean_inj)
                  X_enc.loc[X_enc.index[val_idx], f'{col}_fat_te'] = X.iloc[val_idx][col].map(smoothed_fat).fillna(global_mean_fat)
          return X_enc

      # Test combinations
      print('=== FEATURE COMBINATIONS WITH TARGET ENCODING ===')

      # 1. Raw + TE (smoothed)
      for s in [5, 10, 20, 50]:
          X_te = target_encode_oof(X, y, high_card, skf, smoothing=s)
          scores = []
          for tr, val in skf.split(X_te, y):
              preds_proba = np.zeros((len(val), 3))
              models = [
                  xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                     subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                     reg_alpha=0.1, reg_lambda=1.0,
                                     eval_metric='mlogloss', random_state=42, n_jobs=-1),
                  xgb.XGBClassifier(max_depth=4, learning_rate=0.03, n_estimators=800,
                                     subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                     reg_alpha=0.1, reg_lambda=1.0,
                                     eval_metric='mlogloss', random_state=42, n_jobs=-1),
                  lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500,
                                      subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                      random_state=42, n_jobs=-1, verbose=-1),
                  RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
                  ExtraTreesClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
              ]
              for m in models:
                  m.fit(X_te.iloc[tr], y[tr])
                  preds_proba += m.predict_proba(X_te.iloc[val])
              preds = np.argmax(preds_proba, axis=1)
              scores.append(accuracy_score(y[val], preds))
          print(f'  smooth={s}: {np.mean(scores):.4f} ± {np.std(scores):.4f}')

      # 2. Engineered + TE
      X_eng = make_features(X)
      X_eng_te = target_encode_oof(X_eng, y, high_card, skf, smoothing=10)
      scores = []
      for tr, val in skf.split(X_eng_te, y):
          preds_proba = np.zeros((len(val), 3))
          models = [
              xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500,
                                 subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                 reg_alpha=0.1, reg_lambda=1.0,
                                 eval_metric='mlogloss', random_state=42, n_jobs=-1),
              xgb.XGBClassifier(max_depth=4, learning_rate=0.03, n_estimators=800,
                                 subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                 reg_alpha=0.1, reg_lambda=1.0,
                                 eval_metric='mlogloss', random_state=42, n_jobs=-1),
              lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500,
                                  subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                  random_state=42, n_jobs=-1, verbose=-1),
              RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
              ExtraTreesClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
          ]
          for m in models:
              m.fit(X_eng_te.iloc[tr], y[tr])
              preds_proba += m.predict_proba(X_eng_te.iloc[val])
          preds = np.argmax(preds_proba, axis=1)
          scores.append(accuracy_score(y[val], preds))
      print(f'  engineered+TE(10): {np.mean(scores):.4f} ± {np.std(scores):.4f}')
      " 2>&1
      )
  ⎿  === FEATURE COMBINATIONS WITH TARGET ENCODING ===
       smooth=5: 0.6298 ± 0.0085
       smooth=10: 0.6329 ± 0.0085
       smooth=20: 0.6318 ± 0.0120
       smooth=50: 0.6258 ± 0.0089
       engineered+TE(10): 0.6278 ± 0.0065
  ⎿  (timeout 10m)

                                                                                                                                                             04:33 PM claude-opus-4-6
● 0.6329 CV with smoothing=10 target encoding! Let me squeeze more out.

● Bash(python3 -c "
      import pandas as pd, numpy as np
      from sklearn.model_selection import StratifiedKFold
      from sklearn.preprocessing import LabelEncoder
      from sklearn.metrics import accuracy_score
      from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
      import xgboost as xgb
      import lightgbm as lgb

      df = pd.read_csv('data/training-data.csv')
      df['Class'] = df['Class'].str.strip()
      le = LabelEncoder()
      y = le.fit_transform(df['Class'])
      X = df.drop(columns=['Class'])

      skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

      def target_encode_oof(X, y, cols, skf, smoothing=10):
          X_enc = X.copy()
          y_inj = (y == le.transform(['INJ'])[0]).astype(float)
          y_fat = (y == le.transform(['FAT'])[0]).astype(float)
          for col in cols:
              X_enc[f'{col}_inj_te'] = 0.0
              X_enc[f'{col}_fat_te'] = 0.0
              for tr_idx, val_idx in skf.split(X, y):
                  tr_data = X.iloc[tr_idx]
                  gm_inj = y_inj[tr_idx].mean()
                  gm_fat = y_fat[tr_idx].mean()
                  agg_inj = tr_data.assign(t=y_inj[tr_idx]).groupby(col)['t'].agg(['mean','count'])
                  sm_inj = (agg_inj['count']*agg_inj['mean'] + smoothing*gm_inj) / (agg_inj['count']+smoothing)
                  agg_fat = tr_data.assign(t=y_fat[tr_idx]).groupby(col)['t'].agg(['mean','count'])
                  sm_fat = (agg_fat['count']*agg_fat['mean'] + smoothing*gm_fat) / (agg_fat['count']+smoothing)
                  X_enc.loc[X_enc.index[val_idx], f'{col}_inj_te'] = X.iloc[val_idx][col].map(sm_inj).fillna(gm_inj)
                  X_enc.loc[X_enc.index[val_idx], f'{col}_fat_te'] = X.iloc[val_idx][col].map(sm_fat).fillna(gm_fat)
          return X_enc

      def run_ensemble(X_in, y, skf, models_fn):
          scores = []
          for tr, val in skf.split(X_in, y):
              preds_proba = np.zeros((len(val), 3))
              for m in models_fn():
                  m.fit(X_in.iloc[tr], y[tr])
                  preds_proba += m.predict_proba(X_in.iloc[val])
              preds = np.argmax(preds_proba, axis=1)
              scores.append(accuracy_score(y[val], preds))
          return np.mean(scores), np.std(scores)

      def models_5():
          return [
              xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss',
      random_state=42, n_jobs=-1),
              xgb.XGBClassifier(max_depth=4, learning_rate=0.03, n_estimators=800, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss',
      random_state=42, n_jobs=-1),
              lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42,
      n_jobs=-1, verbose=-1),
              RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
              ExtraTreesClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
          ]

      # Best so far: raw + TE on high_card, smooth=10
      high_card = ['PED_ACC', 'EVENT1', 'EVENT1_I', 'TRAF_CON', 'TRFCON_I', 'REL_JCT', 'RELJCT_I']

      # Try more columns for TE
      all_cat = high_card + ['MAN_COL', 'MANCOL_I', 'REL_RWY', 'LAND_USE', 'TRAF_WAY', 'LGHT_CON', 'LGTCON_I', 'WEATHER', 'WEATHR_I', 'ALCOHOL', 'ALCHL_I', 'REGION', 'NUM_LAN']

      print('=== MORE TE COLUMNS ===')
      for cols_name, cols in [('high_card(7)', high_card), ('all_cat(20)', all_cat)]:
          X_te = target_encode_oof(X, y, cols, skf, smoothing=10)
          m, s = run_ensemble(X_te, y, skf, models_5)
          print(f'  {cols_name}: {m:.4f} ± {s:.4f}')

      # Fine-tune smoothing around 10
      print()
      print('=== SMOOTHING FINE-TUNE ===')
      for s in [7, 8, 10, 12, 15]:
          X_te = target_encode_oof(X, y, high_card, skf, smoothing=s)
          m, std = run_ensemble(X_te, y, skf, models_5)
          print(f'  smooth={s}: {m:.4f} ± {std:.4f}')

      # Try adding PRO target encoding too (3 targets instead of 2)
      print()
      print('=== 3-TARGET ENCODING ===')
      def target_encode_oof_3(X, y, cols, skf, smoothing=10):
          X_enc = X.copy()
          for cls_name in ['INJ', 'FAT', 'PRO']:
              y_cls = (y == le.transform([cls_name])[0]).astype(float)
              for col in cols:
                  X_enc[f'{col}_{cls_name.lower()}_te'] = 0.0
                  for tr_idx, val_idx in skf.split(X, y):
                      tr_data = X.iloc[tr_idx]
                      gm = y_cls[tr_idx].mean()
                      agg = tr_data.assign(t=y_cls[tr_idx]).groupby(col)['t'].agg(['mean','count'])
                      sm = (agg['count']*agg['mean'] + smoothing*gm) / (agg['count']+smoothing)
                      X_enc.loc[X_enc.index[val_idx], f'{col}_{cls_name.lower()}_te'] = X.iloc[val_idx][col].map(sm).fillna(gm)
          return X_enc

      X_te3 = target_encode_oof_3(X, y, high_card, skf, smoothing=10)
      m, s = run_ensemble(X_te3, y, skf, models_5)
      print(f'  3-target TE: {m:.4f} ± {s:.4f}')

      # Larger ensemble: add more model variants
      print()
      print('=== LARGER ENSEMBLES ===')
      def models_7():
          return [
              xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss',
      random_state=42, n_jobs=-1),
              xgb.XGBClassifier(max_depth=4, learning_rate=0.03, n_estimators=800, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss',
      random_state=42, n_jobs=-1),
              xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.7, colsample_bytree=0.7, gamma=0.2, reg_alpha=0.5, reg_lambda=2.0, eval_metric='mlogloss',
      random_state=123, n_jobs=-1),
              lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42,
      n_jobs=-1, verbose=-1),
              lgb.LGBMClassifier(num_leaves=15, max_depth=-1, learning_rate=0.05, n_estimators=700, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42,
      n_jobs=-1, verbose=-1),
              RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
              ExtraTreesClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
          ]

      X_te = target_encode_oof(X, y, high_card, skf, smoothing=10)
      m, s = run_ensemble(X_te, y, skf, models_7)
      print(f'  7-model ensemble + TE: {m:.4f} ± {s:.4f}')
      " 2>&1
      )
  ⎿  === MORE TE COLUMNS ===
       high_card(7): 0.6329 ± 0.0085
       all_cat(20): 0.6276 ± 0.0108

     === SMOOTHING FINE-TUNE ===
       smooth=7: 0.6307 ± 0.0112
       smooth=8: 0.6294 ± 0.0155
       smooth=10: 0.6329 ± 0.0085
       smooth=12: 0.6305 ± 0.0121
       smooth=15: 0.6271 ± 0.0099

     === 3-TARGET ENCODING ===
       3-target TE: 0.6298 ± 0.0116

     === LARGER ENSEMBLES ===
       7-model ensemble + TE: 0.6309 ± 0.0110
  ⎿  (timeout 10m)

● Bash(python3 -c "
      import pandas as pd, numpy as np
      from sklearn.model_selection import StratifiedKFold
      from sklearn.preprocessing import LabelEncoder
      from sklearn.metrics import accuracy_score
      from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
      import xgboost as xgb
      import lightgbm as lgb

      df = pd.read_csv('data/training-data.csv')
      df['Class'] = df['Class'].str.strip()
      le = LabelEncoder()
      y = le.fit_transform(df['Class'])
      X = df.drop(columns=['Class'])

      # Check stability across different CV seeds
      high_card = ['PED_ACC', 'EVENT1', 'EVENT1_I', 'TRAF_CON', 'TRFCON_I', 'REL_JCT', 'RELJCT_I']

      def target_encode_oof(X, y, cols, skf, smoothing=10):
          X_enc = X.copy()
          y_inj = (y == le.transform(['INJ'])[0]).astype(float)
          y_fat = (y == le.transform(['FAT'])[0]).astype(float)
          for col in cols:
              X_enc[f'{col}_inj_te'] = 0.0
              X_enc[f'{col}_fat_te'] = 0.0
              for tr_idx, val_idx in skf.split(X, y):
                  tr_data = X.iloc[tr_idx]
                  gm_inj = y_inj[tr_idx].mean()
                  gm_fat = y_fat[tr_idx].mean()
                  agg_inj = tr_data.assign(t=y_inj[tr_idx]).groupby(col)['t'].agg(['mean','count'])
                  sm_inj = (agg_inj['count']*agg_inj['mean'] + smoothing*gm_inj) / (agg_inj['count']+smoothing)
                  agg_fat = tr_data.assign(t=y_fat[tr_idx]).groupby(col)['t'].agg(['mean','count'])
                  sm_fat = (agg_fat['count']*agg_fat['mean'] + smoothing*gm_fat) / (agg_fat['count']+smoothing)
                  X_enc.loc[X_enc.index[val_idx], f'{col}_inj_te'] = X.iloc[val_idx][col].map(sm_inj).fillna(gm_inj)
                  X_enc.loc[X_enc.index[val_idx], f'{col}_fat_te'] = X.iloc[val_idx][col].map(sm_fat).fillna(gm_fat)
          return X_enc

      print('=== CV STABILITY ACROSS SEEDS ===')
      for seed in [42, 123, 456, 789, 2024]:
          skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
          X_te = target_encode_oof(X, y, high_card, skf, smoothing=10)
          scores = []
          for tr, val in skf.split(X_te, y):
              preds_proba = np.zeros((len(val), 3))
              models = [
                  xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss',
       random_state=42, n_jobs=-1),
                  xgb.XGBClassifier(max_depth=4, learning_rate=0.03, n_estimators=800, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss',
       random_state=42, n_jobs=-1),
                  lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42,
      n_jobs=-1, verbose=-1),
                  RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
                  ExtraTreesClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
              ]
              for m in models:
                  m.fit(X_te.iloc[tr], y[tr])
                  preds_proba += m.predict_proba(X_te.iloc[val])
              preds = np.argmax(preds_proba, axis=1)
              scores.append(accuracy_score(y[val], preds))
          print(f'  seed={seed}: {np.mean(scores):.4f} ± {np.std(scores):.4f}  folds={[f\"{s:.4f}\" for s in scores]}')
      " 2>&1
      )
  ⎿  === CV STABILITY ACROSS SEEDS ===
       seed=42: 0.6329 ± 0.0085  folds=['0.6239', '0.6302', '0.6302', '0.6313', '0.6492']
       seed=123: 0.6262 ± 0.0222  folds=['0.6060', '0.6000', '0.6492', '0.6547', '0.6212']
       seed=456: 0.6249 ± 0.0044  folds=['0.6295', '0.6246', '0.6190', '0.6302', '0.6212']
       seed=789: 0.6309 ± 0.0103  folds=['0.6362', '0.6380', '0.6145', '0.6235', '0.6425']
       seed=2024: 0.6258 ± 0.0061  folds=['0.6172', '0.6291', '0.6291', '0.6335', '0.6201']
  ⎿  (timeout 10m)

                                                                                                                                                             04:38 PM claude-opus-4-6
● Stable across seeds (~0.628 average). Now let me generate the submission.

● Bash(python3 -c "
      import pandas as pd, numpy as np
      from sklearn.preprocessing import LabelEncoder
      from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
      import xgboost as xgb
      import lightgbm as lgb

      df = pd.read_csv('data/training-data.csv')
      df_test = pd.read_csv('data/testing-data.csv')
      df['Class'] = df['Class'].str.strip()
      le = LabelEncoder()
      y = le.fit_transform(df['Class'])
      X = df.drop(columns=['Class'])
      X_test = df_test.drop(columns=['Class'], errors='ignore').reindex(columns=X.columns, fill_value=0)

      high_card = ['PED_ACC', 'EVENT1', 'EVENT1_I', 'TRAF_CON', 'TRFCON_I', 'REL_JCT', 'RELJCT_I']
      smoothing = 10

      # Target encode using full training data for both train and test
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

      print(f'Train features: {X_tr_te.shape}')
      print(f'Test features: {X_test_te.shape}')

      # Train ensemble on full training data and predict
      models = [
          xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss',
      random_state=42, n_jobs=-1),
          xgb.XGBClassifier(max_depth=4, learning_rate=0.03, n_estimators=800, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss',
      random_state=42, n_jobs=-1),
          lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42,
      n_jobs=-1, verbose=-1),
          RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
          ExtraTreesClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
      ]

      preds_proba = np.zeros((len(X_test_te), 3))
      for i, m in enumerate(models):
          m.fit(X_tr_te, y)
          proba = m.predict_proba(X_test_te)
          preds_proba += proba
          print(f'Model {i+1} trained. Test predictions distribution: {np.argmax(proba, axis=1).tolist()[:10]}...')

      preds = np.argmax(preds_proba, axis=1)
      preds_labels = le.inverse_transform(preds)

      submission = pd.DataFrame({'id': range(1, len(preds_labels) + 1), 'Class': preds_labels})
      submission.to_csv('data/submission.csv', index=False)

      print(f'\nSubmission saved: {len(submission)} rows')
      print(f'Class distribution:')
      print(submission['Class'].value_counts())
      " 2>&1
      )
  ⎿  Train features: (4476, 52)
     Test features: (1120, 52)
     Model 1 trained. Test predictions distribution: [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]...
     Model 2 trained. Test predictions distribution: [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]...
     Model 3 trained. Test predictions distribution: [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]...
     Model 4 trained. Test predictions distribution: [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]...
     Model 5 trained. Test predictions distribution: [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]...

     Submission saved: 1120 rows
     Class distribution:
     Class
     PRO    649
     INJ    471
     Name: count, dtype: int64
  ⎿  (timeout 5m)

● Bash(python3 -c "
      import pandas as pd, numpy as np
      from sklearn.preprocessing import LabelEncoder
      from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
      import xgboost as xgb
      import lightgbm as lgb

      df = pd.read_csv('data/training-data.csv')
      df_test = pd.read_csv('data/testing-data.csv')
      df['Class'] = df['Class'].str.strip()
      le = LabelEncoder()
      y = le.fit_transform(df['Class'])
      X = df.drop(columns=['Class'])
      X_test = df_test.drop(columns=['Class'], errors='ignore').reindex(columns=X.columns, fill_value=0)

      print('Classes:', le.classes_)  # FAT=0, INJ=1, PRO=2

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

      # Get ensemble probabilities
      models = [
          xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss',
      random_state=42, n_jobs=-1),
          xgb.XGBClassifier(max_depth=4, learning_rate=0.03, n_estimators=800, subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, eval_metric='mlogloss',
      random_state=42, n_jobs=-1),
          lgb.LGBMClassifier(num_leaves=31, max_depth=3, learning_rate=0.05, n_estimators=500, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42,
      n_jobs=-1, verbose=-1),
          RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
          ExtraTreesClassifier(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1),
      ]

      preds_proba = np.zeros((len(X_test_te), 3))
      for m in models:
          m.fit(X_tr_te, y)
          preds_proba += m.predict_proba(X_test_te)
      preds_proba /= len(models)  # normalize to probabilities

      # Check FAT predictions
      print(f'\\nMax FAT probability: {preds_proba[:, 0].max():.4f}')
      print(f'Top 10 FAT probabilities: {sorted(preds_proba[:, 0], reverse=True)[:10]}')
      print(f'Rows with FAT prob > 0.1: {(preds_proba[:, 0] > 0.1).sum()}')
      print(f'Rows with FAT prob > 0.05: {(preds_proba[:, 0] > 0.05).sum()}')

      # Check PRO vs INJ margin
      margins = preds_proba[:, 2] - preds_proba[:, 1]  # PRO - INJ
      print(f'\\nPRO-INJ margin stats: mean={margins.mean():.4f}, min={margins.min():.4f}, max={margins.max():.4f}')
      print(f'Close calls (|margin| < 0.05): {(abs(margins) < 0.05).sum()}')
      print(f'Close calls (|margin| < 0.1): {(abs(margins) < 0.1).sum()}')
      " 2>&1
      )
  ⎿  Classes: ['FAT' 'INJ' 'PRO']

     Max FAT probability: 0.2573
     Top 10 FAT probabilities: [np.float64(0.25726956847087473), np.float64(0.2501735608133868), np.float64(0.16521694353640165), np.float64(0.1112976238556053),
     np.float64(0.10693581205200298), np.float64(0.08316041785631538), np.float64(0.07974540465409947), np.float64(0.07547535584837416), np.float64(0.07435459039070672),
     np.float64(0.07209637686808476)]
     Rows with FAT prob > 0.1: 5
     Rows with FAT prob > 0.05: 19

     PRO-INJ margin stats: mean=0.0394, min=-0.9980, max=0.9316
     Close calls (|margin| < 0.05): 124
     Close calls (|margin| < 0.1): 235
  ⎿  (timeout 5m)

                                                                                                                                                                 04:39 PM <synthetic>
  ⎿  You've hit your limit · resets 8pm (Europe/Madrid)

✻ Baked for 16m 15s

─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
  Showing detailed transcript · ctrl+o to toggle · ctrl+e to show all

```****