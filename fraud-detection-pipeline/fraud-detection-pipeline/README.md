# Fraudulent Transaction Detection ML Pipeline

An end-to-end, leak-free Python machine learning pipeline for detecting fraudulent financial transactions under severe class imbalance using **scikit-learn**, **imbalanced-learn**, **pandas**, **numpy**, and **matplotlib**.

## What It Does

1. **Data Simulation & Validation (`src/fraud_pipeline/data.py`)**
   - Generates a realistic imbalanced transaction dataset (`~1.8%` fraud by default) with per-account spending baselines, temporal patterns, merchant categories, channels, device age, and distance from home — or loads your own CSV with strict schema and value checks.
2. **Leak-Free Feature Engineering (`src/fraud_pipeline/features.py`)**
   - Computes behavioral and temporal features via a scikit-learn `TransformerMixin` (`TransactionFeatureEngineer`):
     - `log_amount`, `amount_to_account_ratio`, `amount_zscore_account`, `amount_to_category_ratio`, `is_high_amount`
     - Cyclical time encoding (`hour_sin`, `hour_cos`), `is_night`, `is_weekend`, `log_tx_time_delta` (inter-transaction velocity)
     - Geospatial & device signals: `log_distance`, `amount_per_km`, `is_new_device`, `intl_online_interaction`
   - Fits reference group statistics strictly on training folds and handles unseen accounts/categories gracefully.
3. **Imbalanced Learning & Model Benchmarking (`src/fraud_pipeline/models.py`)**
   - Uses `imblearn.pipeline.Pipeline` so resampling happens **inside each cross-validation fold** (preventing synthetic data leakage into validation/test splits).
   - Benchmarks **5 imbalance strategies**: `baseline`, `smote`, `undersample`, `smote_tomek`, `class_weight`.
   - Benchmarks **3 classifiers**: `logistic_regression`, `random_forest`, `hist_gradient_boosting`.
4. **Evaluation, Threshold Tuning & Cost-Sensitive Metrics (`src/fraud_pipeline/evaluation.py`)**
   - **Stratified K-Fold Cross-Validation** collecting out-of-fold (OOF) probabilities.
   - **AUC-PR vs AUC-ROC**: Contrasts Precision-Recall AUC (sensitive to rare-class ranking quality) against ROC-AUC (which can look artificially high when negatives dominate).
   - **Threshold Tuning**: Sweeps decision thresholds `[0.02 .. 0.98]` on OOF probabilities to optimize expected cost, F1, or F2, then evaluates the tuned threshold on the held-out test set.
   - **Cost-Sensitive Financial Model**: Quantifies False Positive review/friction cost, True Positive investigation cost, and False Negative fraud losses (`missed_fraud_fixed_cost + amount`), reporting total cost and net savings compared to a no-model baseline.
5. **Diagnostic Plots (`src/fraud_pipeline/visualization.py`)**
   - Automatically saves 4 PNG charts under `outputs/plots/`:
     - `roc_vs_pr_curves.png`
     - `threshold_and_cost_tuning.png`
     - `strategy_comparison.png`
     - `test_confusion_matrices.png`

## Project Structure & Data Flow

```text
fraud-detection-pipeline/
├── README.md
├── requirements.txt
├── pyproject.toml
├── run_pipeline.py                 # Convenience CLI launcher
├── src/fraud_pipeline/
│   ├── config.py                   # CostConfig, PipelineConfig & validation
│   ├── data.py                     # Synthetic generator, CSV loader & validation
│   ├── features.py                 # TransactionFeatureEngineer + ColumnTransformer
│   ├── models.py                   # Imbalance samplers + classifiers in ImbPipeline
│   ├── evaluation.py               # Stratified CV, AUC-PR/ROC, threshold & cost tuning
│   ├── visualization.py            # Matplotlib figures
│   └── pipeline.py                 # End-to-end orchestrator & CLI
└── tests/
    ├── test_data_and_features.py   # Schema, invalid input, leakage/index tests
    ├── test_models_and_eval.py     # Samplers, CV, threshold sweep, cost math tests
    └── test_end_to_end.py          # Full pipeline, custom CSV, CLI error tests
```

Data flows linearly without leakage:
`Raw CSV / Synthetic Data` -> `Validate` -> `Stratified Train/Test Split` -> `Stratified K-Fold CV (fit FeatureEngineer -> fit Sampler -> fit Classifier on train fold only)` -> `OOF Threshold Tuning` -> `Final Fit on Full Train -> Held-Out Test Evaluation -> JSON/CSV/Plots`.

## Setup & One-Click Run

The easiest way to run the project (automatically creates `.venv` and installs `imbalanced-learn` / `imblearn` and all dependencies if missing):

### Windows (PowerShell or CMD)
```powershell
.\run.bat
```
Run tests with:
```powershell
.\run.bat test
```

### macOS / Linux
```bash
chmod +x run.sh
./run.sh
```
Run tests with:
```bash
./run.sh test
```

### Manual Setup (Alternative)
If you prefer managing your own environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # On macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
> **Note:** `run_pipeline.py` also automatically detects `.venv` (if present) or installs missing dependencies such as `imbalanced-learn` (`imblearn`) from `requirements.txt` on startup.

## How to Run

### 1. Run with Built-in Synthetic Transactions (Quickest)
```bash
python run_pipeline.py
```

### 2. Run with Custom Options
```bash
python run_pipeline.py --samples 10000 --fraud-rate 0.015 --cv-folds 5 --objective cost --fp-cost 12 --fn-fixed-cost 25 --output-dir outputs
```

### 3. Run on Your Own CSV Dataset
```bash
python run_pipeline.py --input path/to/transactions.csv --output-dir outputs_custom
```
Required CSV columns:
`account_id`, `timestamp_hours`, `amount`, `merchant_category`, `channel`, `distance_from_home_km`, `is_international`, `device_age_days`, `is_fraud` (`0` or `1`). Optional: `transaction_id`.

### 4. Run Automated Tests
```bash
pytest -v
```

## Generated Outputs

After running, inspect `outputs/`:
- `cv_comparison.csv` — All model × strategy combinations ranked by OOF AUC-PR
- `metrics_summary.json` — Full dataset stats, CV metrics, and held-out test metrics (default `0.50` vs tuned threshold)
- `synthetic_transactions.csv` — Generated dataset (when `--input` is omitted)
- `plots/*.png` — ROC vs PR curves, threshold/cost curves, strategy comparison bars, and test confusion matrices
