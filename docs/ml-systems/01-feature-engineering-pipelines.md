# Track 04 — Feature Engineering, Leakage Prevention & Evaluation

```mermaid
flowchart LR
    RAW["Raw Dataset"] --> SPLIT["Split FIRST!\n(Train / Val / Test\nor Time-Series Split)"]
    SPLIT --> FIT["Fit Scaler/Imputer\nONLY on Train Fold"]
    FIT --> TR["Transform Train & Val\n(Zero Data Leakage)"]
    TR --> MOD["Train Model"]
    MOD --> EVAL["Evaluate:\nROC-AUC • PR-AUC • ECE • Brier"]
```

## Golden Rules of Evaluation
1. **Never fit preprocessors before splitting:** computing global mean/std or imputing before train/test split leaks validation distribution statistics into training. Always wrap transforms + estimator inside a `Pipeline`.
2. **Match CV to data geometry:** use **Stratified K-Fold** for imbalanced classification, **Group K-Fold** when users/patients appear multiple times, and **Expanding-Window Time-Series Split** for temporal data (never shuffle time!).
3. **Calibration matters:** high ROC-AUC only proves good *ranking*, not truthful probabilities. Measure probability reliability with **Brier Score** and **Expected Calibration Error (ECE)**.

- Code: `src/ml_masterclass/data_eval/` (`preprocessing.py`, `pipeline.py`, `splitters.py`, `metrics.py`, `model_selection.py`)
