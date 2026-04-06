# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an **autonomous ML research framework** for traffic accident severity classification (Kaggle competition). The AI agent iteratively modifies `train.py` to improve `val_accuracy` on a 3-class problem (`FAT`, `INJ`, `PRO`) using a 5-fold stratified cross-validation on ~4,476 training samples.

## Commands

```bash
# Install dependencies (uses uv)
uv sync

# Run a single experiment and capture output
uv run train.py > run.log 2>&1

# Check the result of the last run
grep "^val_accuracy:" run.log

# View experiment history
cat results.tsv
```

## Architecture

The autoresearch loop works as follows:
1. Read `program.md` (agent strategy/instructions)
2. Modify `train.py` with an experimental idea
3. Commit the change
4. Run `uv run train.py > run.log 2>&1`
5. Parse `val_accuracy:` from output
6. If improved → keep commit; else → `git reset --hard`
7. Append result row to `results.tsv` (untracked)

### train.py Structure

The file has two agent-modifiable functions and a fixed harness:

```python
preprocess(df_train, df_test)  # Feature engineering → returns X, y, X_test
get_model()                     # Model selection → returns classifier
main()                          # Fixed: CV loop, metric output, submission.csv
```

The output must include `val_accuracy: <float>` on its own line for the harness to parse it.

### Data

- `data/Accidentes22_trn.csv` — 4,476 rows, 38 features + `Class` target
- `data/Accidentes22_tst.csv` — 1,120 rows, no target (for `submission.csv`)
- `data/Diccionario de Datos_Accidentes_info.md` — feature dictionary (consult when engineering features)

### Current Best Configuration (val_accuracy: 0.6251)

**Model:**
```python
ExtraTreesClassifier(n_estimators=1000, max_features="log2", min_samples_split=20, random_state=0, n_jobs=-1)
```

**Key preprocessing steps:**
- Fill all missing values with `-1` sentinel
- Cyclical encoding: `MONTH` (period 12), `HOUR_I` (period 24) → sin/cos features
- Binary flags: `REGION_SOUTH` (Region==3), `SPEED_55_PLUS` (SPD_LIM>=55), `PED_INVOLVED`, `ALCOHOL_FLAG`, `IS_WEEKEND`
- Column alignment between train/test after feature engineering

### Ideas Already Tried (from results.tsv — do not repeat)

- HistGradientBoosting (too slow, >28s per fold)
- RandomForest variants
- Manual target encoding
- One-hot encoding categorical features
- Feature selection by importance
- Bucketizing continuous features
- Density features (VEH/PED per lane)
- VotingClassifier ensembles

## Experiment Constraints

- Time budget per run: 5 minutes wall clock (enforced by the harness)
- Metric: `val_accuracy` (mean of 5-fold stratified CV)
- Do not modify `main()` or the evaluation harness
- Commits should be atomic: one idea per commit with a descriptive message
- `results.tsv`, `run.log`, `low_imp.txt` are intentionally untracked

## Mandatory documentation rule

**Every experiment that runs must be logged in `results.tsv` before committing or discarding.**

The correct order is always: run → log → then keep or `git reset --hard`. Skipping the log means future agents repeat failed experiments. The `program.md` "What has been tried" table and `results.tsv` are the institutional memory — keep both in sync after each run. When proposing a new idea, always check these first.
