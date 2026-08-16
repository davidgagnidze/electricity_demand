# Model Card: Dayton Demand Forecasts

## Intended Use

Two XGBoost regressors predict exact Dayton electricity demand one hour (`h1`)
and 24 hours (`h24`) after a forecast origin. They are research artifacts for a
portfolio case study, not models approved for grid operations, trading, or
reliability decisions.

## Evaluation

| Split | Period | Use |
|---|---|---|
| Train | through 2015-12-31 | Fit models and feature statistics |
| Validation | 2016 | Select weather features and hyperparameters |
| Test | 2017-01-01 through 2018-08-03 | Retrospective reporting |

Targets use clock-time lookup and must remain inside the origin row's split.
Missing or duplicated future hours are invalid. After selection, each final
model is refit on train plus validation and evaluated on test.

| Horizon | Test rows | MAE | RMSE | P95 absolute error | Persistence MAE |
|---:|---:|---:|---:|---:|---:|
| h1 | 13,892 | 16.69 MW | 24.69 MW | 44.71 MW | 62.35 MW |
| h24 | 13,869 | 107.40 MW | 142.83 MW | 291.84 MW | 161.83 MW |

The test period later informed additional comparisons and presentation choices.
It is therefore not untouched external validation.

## Inputs

- Current and lagged load available at the forecast origin.
- Past-only rolling load summaries.
- Calendar encodings and timestamp-quality flags.
- Selected ERA5 values observed at the forecast-origin hour.

No future load or weather is used. Current load dominates h1 gain importance;
weather features have relatively small model-specific importance.

## Alert Interpretation

Training-load thresholds are p95 = 2,749 MW and p99 = 3,142 MW. Thresholding
the regression output gives retrospective high-demand alerts; it does not make
the models calibrated risk classifiers. H1 detects 466 of 485 p95 test hours
and all 14 p99 hours. H24 detects 254 of 485 p95 hours and 2 of 14 p99 hours.

## Limitations

- Load timestamps are timezone-naive and assumed to be Dayton local time.
- Repeated fall-back hours cannot be uniquely mapped to weather without source
  UTC offsets; ambiguous target and lag lookups are excluded.
- ERA5 is single-location retrospective reanalysis, not a live forecast.
- Results cover one region and one historical regime.
- Forecasts have no calibrated uncertainty intervals.
- P99 metrics are unstable because only 14 test observations are positive.
- Gain importance is not causal and can be distorted by correlated inputs.
- The dashboard displays saved predictions and performs no online inference.

Reproduction commands and further caveats are in [README.md](README.md).
