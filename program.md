# autoresearch — Traffic Accident Classification

Adaptation of karpathy/autoresearch for tabular ML classification.
The goal: autonomously find the best scikit-learn classifier for predicting
traffic accident severity (FAT / INJ / PRO) on the Accidentes22 dataset.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar24`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**:
   - `README.md` — repository context.
   - `train.py` — the only file you modify. Contains preprocessing, model, and the fixed evaluation loop.
   - `data/Diccionario de Datos_ Accidentes_info.md` — feature descriptions for the dataset (read this carefully before feature engineering).
4. **Verify data exists**: Check that `data/Accidentes22_trn.csv` and `data/Accidentes22_tst.csv` exist.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## The task

**Dataset**: US traffic accident records.
**Target variable**: `Class` — consequences of each accident:
- `FAT` — fatalities
- `INJ` — injuries (but no fatalities)
- `PRO` — property damage only

**Data files**:
- `data/Accidentes22_trn.csv` — training data (includes `Class` column)
- `data/Accidentes22_tst.csv` — test data (`Class` column is empty — this is what you predict)
- `data/submission.csv` — Kaggle submission output (generated automatically by `train.py`)

## Experimentation

Run an experiment with:

```
uv run train.py > run.log 2>&1
```

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game:
  - `preprocess()`: imputation strategy, encoding (one-hot, ordinal, target), normalization, feature selection, new engineered features.
  - `get_model()`: switch classifier type and tune its hyperparameters.
  - Top-level constants: `N_FOLDS`, `RANDOM_STATE`.

**What you CANNOT do:**
- Modify the `main()` evaluation loop — it is the ground truth metric harness.
- Change data file paths or the submission format.
- Install new packages. Only use what's available: `pandas`, `numpy`, `scikit-learn`, `matplotlib`.

**The goal is simple: get the highest val_accuracy.** The metric is mean accuracy across 5 stratified cross-validation folds. Higher is better.

**Simplicity criterion**: All else being equal, simpler is better. A 0.001 gain that adds 30 lines of hacky code is probably not worth it. A 0.001 gain from a clean change? Keep it. Removing complexity with equal or better results is always a win.

**The first run**: Your very first run should always be the baseline — run `train.py` as-is to establish the starting point before making any changes.

## Output format

When the script finishes it prints a summary like this:

```
fold 1: 0.812345
fold 2: 0.808123
fold 3: 0.815678
fold 4: 0.810234
fold 5: 0.813456
---
val_accuracy:    0.811967
val_std:         0.002618
total_seconds:   12.3
model:           RandomForestClassifier
n_features:      38
n_train:         45000
n_test:          15000
```

Extract the key metric from the log:

```
grep "^val_accuracy:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated).

The TSV has a header row and 5 columns:

```
commit	val_accuracy	total_seconds	status	description
```

1. git commit hash (short, 7 chars)
2. val_accuracy achieved (e.g. `0.811967`) — use `0.000000` for crashes
3. total_seconds (e.g. `12.3`) — use `0.0` for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_accuracy	total_seconds	status	description
a1b2c3d	0.811967	12.3	keep	baseline (RandomForest 100 trees)
b2c3d4e	0.819234	18.7	keep	n_estimators=500 class_weight=balanced
c3d4e5f	0.807000	8.5	discard	DecisionTree max_depth=10
d4e5f6g	0.000000	0.0	crash	HistGradientBoosting import error
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar24`).

LOOP FOREVER:

1. Look at the git state: current branch/commit.
2. Tune `train.py` with an experimental idea — edit `preprocess()`, `get_model()`, or constants.
3. `git commit`
4. Run the experiment: `uv run train.py > run.log 2>&1`
5. Read results: `grep "^val_accuracy:\|^total_seconds:" run.log`
6. If grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the error and attempt a fix. Give up after a few failed attempts.
7. Record the results in `results.tsv` (do NOT commit this file — leave it untracked).
8. If `val_accuracy` improved (higher than previous best) → keep the commit, advance the branch.
9. If `val_accuracy` is equal or worse → `git reset --hard HEAD~1` to discard the commit and revert.

**Crashes**: If a run crashes due to something obvious and easy (typo, missing import), fix and re-run. If the idea is fundamentally broken, log as `crash` and move on.

**Timeout**: Each experiment should run in under 5 minutes. If it exceeds this, kill it and treat as failure.

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue. You are autonomous. If you run out of ideas, think harder. The loop runs until the human interrupts you, period.

## Ideas to explore (not exhaustive)

- **Model variety**: try at least 3 different classifier types before tuning deeply. Good candidates: `RandomForestClassifier`, `GradientBoostingClassifier`, `HistGradientBoostingClassifier`, `SVC`, `LogisticRegression`, `KNeighborsClassifier`, `ExtraTreesClassifier`.
- **Class imbalance**: add `class_weight='balanced'` if FAT/INJ/PRO are imbalanced.
- **Normalization**: `StandardScaler` or `MinMaxScaler` — especially important for SVM and KNN.
- **Drop redundant features**: imputed columns (`_I` suffix) often duplicate originals — try dropping them.
- **Cyclical encoding**: `MONTH` and `HOUR` are cyclical — encode as `sin`/`cos` instead of numeric.
- **Feature selection**: use `RandomForest` feature importances to drop low-importance columns.
- **Ordinal encoding**: some columns have natural order (speed limit, num lanes) — try `OrdinalEncoder` instead of one-hot.
- **Hyperparameter tuning**: `max_depth`, `n_estimators`, `learning_rate`, `min_samples_leaf`, `C`, `gamma`, etc.
- **Binning**: group `SPD_LIM` into coarse buckets (slow / medium / fast / unknown).
- **Interaction features**: e.g. `ALCOHOL * VEH_INVL`, `HOUR_I * LGTCON_I`.

## Descubrimientos y Conclusiones (Resumen)

Tras la ejecución sistemática de múltiples experimentos, se han llegado a las siguientes conclusiones verificadas:
1. **Modelos Basados en Árboles (ExtraTrees)**: El algoritmo `ExtraTreesClassifier` ha demostrado ser consistentemente superior al resto de modelos probados (RandomForest, HistGradientBoosting, MLP, SVC). El carácter totalmente estocástico de sus particiones maneja sorprendentemente bien el ruido intrínseco de nuestro conjunto de datos.
2. **Imputación de Valores Perdidos y Categorías Desconocidas**: El uso de codificadores complejos (Target Encoders) o la sobreimputación de valores perdidos (aquellos codificados originalmente como `9` o `99`) han degradado el rendimiento predictivo. Mantener dichos valores intactos permite a los modelos de árboles agrupar naturalmente la información "desconocida", indicando que la "ausencia de información" es de por sí una señal fuerte para predecir la severidad del accidente.
3. **Regularización y Sobreajuste del Ensemble**: Incrementar la complejidad del ensemble mediante `VotingClassifier` sobre múltiples modelos ExtraTrees provocó una saturación. Identificamos en cambio que utilizar un único `ExtraTreesClassifier`, parametrizado con `min_samples_split=10` y `n_estimators=300`, previene drásticamente el sobreajuste a las hojas de características ruidosas, incrementando la precisión (validación > 0.621) sin perjudicar el coste temporal de cómputo (tiempo ~3.3 segundos).
4. **Ingeniería de Características Negativa**: Diversos intentos de aplicar expansión de One-Hot Encoding así como la exclusión de variables nominalmente repetidas (como las variables predictoras imputadas originales vs no originales) penalizaron el acierto local, confirmando que la representación numérica cruda con selección logarítmica (`max_features="log2"`) procesada por ExtraTrees es el enfoque empíricamente más adecuado para este tipo de dataset heterogéneo tabular de accidentes paramétricos.
