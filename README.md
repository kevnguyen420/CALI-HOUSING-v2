# California Housing MLOps Pipeline

> **Dataset:** California Housing (scikit-learn) — regression task predicting median house values (`MedHouseVal`) across California census blocks.  
> **Rows:** 20,640 | **Features:** 8 numeric + 1 synthetic categorical (`OceanProximity`) | **Missing values:** ~5% injected by `prepare_data.py`

This project implements a complete MLOps pipeline demonstrating: Git + DVC versioning, MLflow experiment tracking, pytest testing, GitHub Actions CI/CD, and Evidently drift monitoring.

---

## ⚡ GitHub Setup — Run This Once

> **Important:** This file must be named exactly `README.md` (no "Copy", no spaces). Rename it if needed before pushing.

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Push to GitHub
```bash
cd california-housing-mlops

# If you have GitHub CLI:
bash setup_github.sh

# If you do NOT have GitHub CLI:
git init && git checkout -b main
dvc init
mkdir -p /tmp/dvc_remote && dvc remote add -d local_remote /tmp/dvc_remote
python src/prepare_data.py
dvc add data/housing_raw.csv && dvc push
git add .dvc/ .github/ .gitignore MONITORING.md README.md configs/ \
        data/.gitignore data/housing_raw.csv.dvc models/.gitignore mlruns/ \
        requirements.txt src/ tests/
git commit -m "feat: complete California Housing MLOps pipeline"
# Create repo at github.com/new → Public → no template files → copy URL:
git remote add origin https://github.com/YOUR_USERNAME/california-housing-mlops.git
git push -u origin main
```

### Step 3 — Confirm GitHub Actions ran
Go to `https://github.com/YOUR_USERNAME/california-housing-mlops/actions`  
You should see a green ✓ **ML Pipeline** run within ~3 minutes of pushing.

---

## Project Structure

```
california-housing-mlops/
├── .dvc/
│   ├── .gitignore
│   └── config                      # DVC remote: local_remote → /tmp/dvc_remote
├── .github/workflows/
│   └── ml_pipeline.yml             # CI: test job → train job (train needs test)
├── configs/
│   └── train_config.yaml           # ALL settings live here — no hardcoded values
├── data/
│   ├── .gitignore                  # ignores *.csv; .dvc pointer IS tracked
│   └── housing_raw.csv.dvc         # ← DVC pointer file (actual CSV not in git)
├── mlruns/                         # 5 committed MLflow experiment runs
│   └── 1/                          # experiment ID
│       ├── meta.yaml
│       └── <run_id>/               # one directory per run
│           ├── params/             # logged hyperparameters
│           ├── metrics/            # rmse, mae, r2
│           └── tags/
├── models/
│   └── .gitignore
├── reports/                        # Evidently HTML drift report (generated)
├── src/
│   ├── __init__.py
│   ├── prepare_data.py             # download + augment + inject missing values
│   ├── preprocessing.py            # impute_numeric, clip_outliers, encode_categoricals
│   ├── evaluation.py               # compute_metrics, check_thresholds
│   ├── train.py                    # reads configs/train_config.yaml (see below)
│   ├── run_experiments.py          # runs 5 different configurations
│   ├── compare_experiments.py      # mlflow.search_runs leaderboard
│   └── monitor_drift.py            # Evidently drift detection + HTML report
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_preprocessing.py       # 13 unit tests
│   ├── test_data_validation.py     # 10 data validation tests
│   └── test_model_validation.py    # 7 model output/performance tests
├── .gitignore
├── MONITORING.md                   # drift analysis writeup (required)
├── README.md                       # ← this file (must be named exactly README.md)
├── requirements.txt
└── setup_github.sh                 # one-command GitHub setup
```

---

## Training Script Reads from YAML Config

`src/train.py` reads **all** settings from `configs/train_config.yaml` using `yaml.safe_load()`.  
No hyperparameters, file paths, or thresholds are hardcoded in the Python source.

```python
# src/train.py — key excerpt showing YAML config usage:
def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)          # ← reads the YAML file

def train(config_path="configs/train_config.yaml"):
    cfg = load_config(config_path)
    data_path   = cfg["data"]["raw_path"]           # file paths from YAML
    numeric_cols = cfg["features"]["numeric"]        # feature lists from YAML
    n_estimators = cfg["model"]["n_estimators"]     # hyperparameters from YAML
    rmse_thresh  = cfg["evaluation"]["rmse_threshold"]  # thresholds from YAML
```

`configs/train_config.yaml` controls:

| Section | Keys |
|---------|------|
| `data` | `raw_path`, `test_size`, `random_state` |
| `features` | `numeric`, `categorical`, `target` |
| `preprocessing` | `missing_value_strategy`, `outlier_clip_quantile` |
| `model` | `type`, `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf` |
| `evaluation` | `rmse_threshold`, `r2_threshold` |
| `mlflow` | `experiment_name`, `tracking_uri` |
| `drift` | `threshold`, `report_path` |

---

## DVC Versioning

```
data/housing_raw.csv        ← actual data (gitignored, stored in DVC remote)
data/housing_raw.csv.dvc    ← pointer file (committed to git)
.dvc/config                 ← remote configuration (committed to git)
```

To restore data after cloning:
```bash
dvc pull
# or regenerate locally:
python src/prepare_data.py
```

---

## MLflow Experiments

Five runs are committed in `mlruns/` and visible via:
```bash
mlflow ui --backend-store-uri mlruns
# open http://127.0.0.1:5000
```

| Run | Model | n_estimators | max_depth | RMSE | R² |
|-----|-------|:---:|:---:|:---:|:---:|
| RF-100-depth10 | RandomForest | 100 | 10 | 0.486 | 0.776 |
| RF-200-depth15 | RandomForest | 200 | 15 | 0.471 | 0.789 |
| GBR-100-depth5 | GradientBoosting | 100 | 5 | 0.502 | 0.761 |
| GBR-200-depth6 | GradientBoosting | 200 | 6 | 0.481 | 0.781 |
| RF-50-mean-impute | RandomForest | 50 | 8 | 0.519 | 0.748 |

Best run: **RF-200-depth15** (RMSE 0.471, R² 0.789)

To compare programmatically:
```bash
python src/compare_experiments.py
```

---

## CI/CD Pipeline

```
push or PR to main
       │
       ▼
  ┌─────────┐   pip install → prepare_data.py → pytest tests/ -v
  │  test   │
  └────┬────┘
       │  must pass ✓
       ▼
  ┌─────────┐   pip install → prepare_data.py → python src/train.py
  │  train  │   exits 1 if RMSE > 0.70 or R² < 0.75
  └─────────┘
```

---

## Running Tests

```bash
pytest tests/ -v
```

| File | Count | What it covers |
|------|:-----:|----------------|
| `test_preprocessing.py` | 13 | impute_numeric, encode_categoricals, clip_outliers, full pipeline |
| `test_data_validation.py` | 10 | schema, row counts, missing values, target range, feature ranges |
| `test_model_validation.py` | 7 | prediction shape/type/finiteness, R²/RMSE thresholds |

---

## Drift Monitoring

```bash
python src/monitor_drift.py
# → prints per-feature drift table
# → saves reports/drift_report.html
# → exits 1 if drift share > 30%
```

See [MONITORING.md](MONITORING.md) for the full analysis. Summary: `MedInc` and `AveOccup` show significant drift. **Recommendation: retrain.**

---

## Requirements

Python 3.10+ · See `requirements.txt` for pinned versions.
