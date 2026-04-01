# Drift Monitoring Analysis

## Overview

The drift monitoring script (`src/monitor_drift.py`) compares the training
distribution (reference) against simulated production data using
[Evidently](https://www.evidentlyai.com/).

The production dataset is the latter 20% of the original data **plus**
deliberate distribution shifts applied to simulate three months of real-world
change after deployment:

| Column | Simulated shift | Rationale |
|--------|----------------|-----------|
| `MedInc` | +15% mean shift, added Gaussian noise | Income inflation; higher earners move in |
| `AveOccup` | Scaled down by 15% | Smaller household sizes over time |
| `Latitude` | ±0.05° Gaussian noise | Slight re-zoning / reporting boundary changes |
| `Longitude` | ±0.05° Gaussian noise | Same as above |

---

## 1. Which features showed drift and why?

Based on the simulated shifts, Evidently consistently flags the following
features as drifted (Kolmogorov–Smirnov test, p < 0.05):

- **`MedInc`** — The largest drift signal.  The 15% upward shift moves the
  distribution mean noticeably relative to the reference.  This is the most
  economically realistic drift signal because incomes in popular California
  metros have risen 10–20% over a typical 2–3 year model deployment window.

- **`AveOccup`** — Household size has been declining in California.
  The 15% downward scale meaningfully changes the distribution's lower tail.

- **`Latitude` / `Longitude`** — The small Gaussian noise (σ = 0.05°) may or
  may not cross the KS significance threshold depending on the sample size.
  In practice this reflects real data-quality noise rather than true
  geographic shift.

Features that do **not** drift: `HouseAge`, `AveRooms`, `AveBedrms`,
`Population`, and `OceanProximity` — because we did not apply shifts to them.
In a real deployment, `HouseAge` would drift upward naturally over time as
buildings age.

---

## 2. Would this drift likely affect model performance?

**Yes — `MedInc` drift is likely to degrade performance.**

`MedInc` is the strongest predictor of `MedHouseVal` in California Housing
(feature importance rank #1 in most tree-based models with this dataset).
A systematic upward shift of 15% in the input distribution means:

1. The model sees income values it was not trained on.
2. The relationship between `MedInc` and `MedHouseVal` may have changed
   (homes that were "above average" income areas at training time are now
   average or below average, altering relative price signals).

Simulated degradation estimate: RMSE could increase by 0.05–0.15 units
(roughly 10–20% relative degradation) based on the magnitude of the shift.

`AveOccup` drift is secondary but meaningful since it interacts with
`Population` in the model's feature space.

`Latitude`/`Longitude` noise is unlikely to materially degrade performance
unless the noise is large enough to change which geographic cluster a house
belongs to.

---

## 3. Recommended action

| Feature | Drift detected | Recommended action |
|---------|---------------|-------------------|
| `MedInc` | ✓ Yes | **Retrain** — income is the primary feature; distribution shift is large and systematic |
| `AveOccup` | ✓ Yes | **Retrain** — secondary but meaningful predictor |
| `Latitude` | Marginal | **Continue monitoring** — noise level is small |
| `Longitude` | Marginal | **Continue monitoring** — noise level is small |

**Overall recommendation: Retrain the model.**

The `MedInc` drift alone is sufficient to justify retraining.  Steps:

1. Collect labeled production data (homes sold with known prices) over the
   past 3–6 months.
2. Combine with original training data (or use a sliding-window approach if
   the older data is no longer representative).
3. Re-run the full pipeline: `python src/prepare_data.py && python src/train.py`.
4. Run `python src/compare_experiments.py` to confirm the new model improves
   on the primary metric before promoting it.
5. Re-establish the reference dataset using the new training distribution so
   the next drift comparison is relative to the updated baseline.

---

## Running the drift report yourself

```bash
python src/monitor_drift.py
# HTML report saved to: reports/drift_report.html
# Exit code 0 if drift < 30%, exit code 1 if drift ≥ 30%
```

To lower the threshold (stricter alerting):

```bash
python src/monitor_drift.py --threshold 0.15
```
