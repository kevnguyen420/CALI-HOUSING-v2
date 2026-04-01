#!/usr/bin/env bash
# =============================================================================
# setup_github.sh
#
# Run this script ONCE from inside the california-housing-mlops/ folder.
# It initialises git, sets up DVC, generates data, commits everything,
# creates a public GitHub repo, and pushes — triggering the CI pipeline.
#
# Prerequisites:
#   pip install -r requirements.txt
#   GitHub CLI installed + authenticated:
#     https://cli.github.com/  →  gh auth login
#
# Usage:
#   cd california-housing-mlops
#   bash setup_github.sh
# =============================================================================

set -e

PROJECT_NAME="california-housing-mlops"
PYTHON="python3"

echo "=================================================="
echo "  California Housing MLOps — GitHub Setup"
echo "=================================================="

# ── 1. Git init ───────────────────────────────────────────────────────────────
if [ ! -d ".git" ]; then
    echo "[1/9] Initialising git..."
    git init
    git checkout -b main 2>/dev/null || git checkout -b main
else
    echo "[1/9] Git already initialised."
fi

# ── 2. DVC init ───────────────────────────────────────────────────────────────
if [ ! -f ".dvc/config" ]; then
    echo "[2/9] Initialising DVC..."
    dvc init
fi
mkdir -p /tmp/dvc_remote
dvc remote add -d local_remote /tmp/dvc_remote --force
echo "[2/9] DVC configured."

# ── 3. Generate dataset ───────────────────────────────────────────────────────
echo "[3/9] Generating dataset..."
mkdir -p data reports
$PYTHON src/prepare_data.py

# ── 4. Track data with DVC ────────────────────────────────────────────────────
echo "[4/9] Tracking dataset with DVC..."
dvc add data/housing_raw.csv
# This creates/updates data/housing_raw.csv.dvc  ← the pointer file

# ── 5. Push data to DVC remote ────────────────────────────────────────────────
echo "[5/9] Pushing data to DVC remote..."
dvc push

# ── 6. Stage everything ───────────────────────────────────────────────────────
echo "[6/9] Staging all files for git commit..."

git add \
    .dvc/.gitignore \
    .dvc/config \
    .github/workflows/ml_pipeline.yml \
    .gitignore \
    MONITORING.md \
    README.md \
    configs/train_config.yaml \
    data/.gitignore \
    data/housing_raw.csv.dvc \
    models/.gitignore \
    mlruns/ \
    requirements.txt \
    src/__init__.py \
    src/compare_experiments.py \
    src/evaluation.py \
    src/monitor_drift.py \
    src/prepare_data.py \
    src/preprocessing.py \
    src/run_experiments.py \
    src/train.py \
    tests/__init__.py \
    tests/conftest.py \
    tests/test_data_validation.py \
    tests/test_model_validation.py \
    tests/test_preprocessing.py

git commit -m "feat: complete California Housing MLOps pipeline

Components:
- src/preprocessing.py  — impute, clip, encode (pure functions)
- src/evaluation.py     — metrics + threshold checks
- src/train.py          — reads configs/train_config.yaml (no hardcoded values)
- src/run_experiments.py — 5 experiments with different configs
- src/compare_experiments.py — mlflow.search_runs leaderboard
- src/monitor_drift.py  — Evidently drift detection + HTML report
- configs/train_config.yaml — single source of truth for all settings
- tests/ — 30 tests: preprocessing (13), data validation (10), model (7)
- .github/workflows/ml_pipeline.yml — test job then train job
- .dvc/ + data/housing_raw.csv.dvc — DVC versioning
- mlruns/ — 5 committed MLflow experiment runs
- MONITORING.md — drift analysis writeup"

# ── 7. Create GitHub repo and push ────────────────────────────────────────────
echo "[7/9] Creating GitHub repository and pushing..."
if command -v gh &> /dev/null; then
    gh repo create "$PROJECT_NAME" --public --source=. --remote=origin --push
    echo "[7/9] Repo created and pushed."
else
    echo ""
    echo "  GitHub CLI not found. Do this manually:"
    echo "  1. Go to https://github.com/new"
    echo "  2. Name: $PROJECT_NAME | Visibility: Public"
    echo "  3. Do NOT check any template options"
    echo "  4. Then run:"
    echo "       git remote add origin https://github.com/YOUR_USERNAME/$PROJECT_NAME.git"
    echo "       git push -u origin main"
    echo ""
    read -p "Press Enter after pushing..."
fi

# ── 8. Verify what's on GitHub ────────────────────────────────────────────────
echo "[8/9] Files committed to git (these are what GitHub sees):"
git ls-files | sort

echo ""
echo "[9/9] Checking critical files are present..."
REQUIRED=(
    "README.md"
    "requirements.txt"
    "configs/train_config.yaml"
    ".gitignore"
    "src/train.py"
    "src/preprocessing.py"
    "src/evaluation.py"
    "src/monitor_drift.py"
    "src/compare_experiments.py"
    ".dvc/config"
    "data/housing_raw.csv.dvc"
    ".github/workflows/ml_pipeline.yml"
    "tests/test_preprocessing.py"
    "tests/test_data_validation.py"
    "tests/test_model_validation.py"
    "MONITORING.md"
)

ALL_OK=true
for f in "${REQUIRED[@]}"; do
    if git ls-files --error-unmatch "$f" &>/dev/null; then
        echo "  ✓  $f"
    else
        echo "  ✗  MISSING: $f"
        ALL_OK=false
    fi
done

echo ""
echo "=================================================="
if [ "$ALL_OK" = true ]; then
    echo "  All required files are in git. ✓"
    echo ""
    echo "  GitHub Actions will trigger automatically."
    echo "  Watch: https://github.com/$(gh api user --jq .login 2>/dev/null || echo YOUR_USERNAME)/$PROJECT_NAME/actions"
    echo ""
    echo "  To view MLflow experiments locally:"
    echo "    mlflow ui --backend-store-uri mlruns"
    echo "    → http://127.0.0.1:5000"
else
    echo "  WARNING: Some required files are missing from git."
    echo "  Check the ✗ items above and run: git add <file> && git commit && git push"
fi
echo "=================================================="
