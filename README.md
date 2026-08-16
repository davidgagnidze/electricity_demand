# Dayton Electricity Demand Forecasting

[![tests](https://github.com/davidgagnidze/electricity_demand/actions/workflows/tests.yml/badge.svg)](https://github.com/davidgagnidze/electricity_demand/actions/workflows/tests.yml)

An end-to-end time-series case study that predicts Dayton electricity demand
one hour (`h1`) and 24 hours (`h24`) ahead. It combines Kaggle load data with
ERA5 weather, handles irregular timestamps explicitly, compares XGBoost with
simple baselines, and evaluates high-demand alerts.

This is a retrospective portfolio project, not a live grid service.

## Dashboard

The Streamlit app uses small committed demo artifacts. You can inspect the
results without downloading the Kaggle data or retraining a model.

```bash
python -m pip install -e .
python -m streamlit run streamlit_app.py
```

![Forecast overview](docs/screenshots/dashboard_overview.png)

| High-demand alerts | Feature drivers |
|---|---|
| ![High-demand confusion matrices](docs/screenshots/peak_risk_matrices.png) | ![XGBoost feature importance](docs/screenshots/feature_drivers.png) |

## Results

`h1` predicts the exact load one hour ahead. `h24` predicts the exact load 24
hours ahead, not total energy use over the next day. MAE is mean absolute error
in megawatts (MW); lower is better.

| Horizon | XGBoost MAE | Persistence MAE | Reduction |
|---:|---:|---:|---:|
| h1 | **16.69 MW** | 62.35 MW | 73.2% |
| h24 | **107.40 MW** | 161.83 MW | 33.6% |

Persistence predicts that future demand will equal demand at the forecast
origin. At h24 this is effectively the previous-day same-hour comparison, so
the dashboard does not display both as distinct baselines.

The fitted h1 model is dominated by current load: XGBoost assigns 90.9% of its
gain importance to `load_current`. A separate no-weather experiment reached
18.78 MW at h1 and 111.01 MW at h24 with HistGradientBoosting. This is a useful
simplicity check, but it does **not** measure weather's causal contribution
because the model and tuning procedure also differ. The defensible conclusion
is that recent load and calendar structure contain most of the signal.

## High-Demand Alerts

P95 and p99 are fixed from training demand only: 2,749 MW and 3,142 MW. The
table evaluates whether the later regression forecasts cross those thresholds.

| Horizon | Level | Precision | Recall | Correct alerts | False alarms | Misses |
|---:|---:|---:|---:|---:|---:|---:|
| h1 | p95 | 94.9% | 96.1% | 466 | 25 | 19 |
| h1 | p99 | 63.6% | 100.0% | 14 | 8 | 0 |
| h24 | p95 | 62.0% | 52.4% | 254 | 156 | 231 |
| h24 | p99 | 11.1% | 14.3% | 2 | 16 | 12 |

The h1 model is promising for retrospective alerting. The h24 model improves
average error but is weak at extreme p99 demand. Only 14 test hours exceed the
training p99 threshold, so the p99 percentages are unstable.

## Method

```mermaid
flowchart LR
    A[Kaggle load] --> C[Timestamp-preserving merge]
    B[Open-Meteo ERA5 weather] --> C
    C --> D[Minimal cleanup]
    D --> E[Past-only features and clock-time targets]
    E --> F[Validation feature selection and XGBoost tuning]
    F --> G[Chronological test evaluation]
    G --> H[Streamlit and DuckDB analysis]
```

The data pipeline writes a source-faithful merge and a modeling input. Minimal
cleanup removes one redundant datetime column and all-null columns, then sorts
rows. It does not fill electricity demand, average duplicate hours, or invent
missing timestamps.

Raw EDA finds 25 missing local clock labels and four duplicated labels. Most
align with daylight-saving transitions; one gap does not. The original rows are
preserved for auditability.

Targets and calendar lags are looked up by local clock timestamp. If a required
hour is absent or duplicated, the value stays missing. A row is also excluded
when its target crosses from train to validation or from validation to test.

## SQL Analysis

DuckDB queries the saved Parquet and CSV evaluation artifacts directly; no
database server or duplicated ETL pipeline is required. SQL is used only for
post-model analysis, while Python remains the source of truth for preparation,
training, and prediction.

| Question | Version-controlled query |
|---|---|
| Does performance change by month? | [`performance_by_month.sql`](sql/performance_by_month.sql) |
| At which hours is the model weakest? | [`performance_by_hour.sql`](sql/performance_by_hour.sql) |
| How reliable are p95/p99 alerts? | [`peak_alert_confusion.sql`](sql/peak_alert_confusion.sql) |
| Does error deteriorate over time? | [`rolling_model_performance.sql`](sql/rolling_model_performance.sql) |

The runner prefers full local artifacts and automatically falls back to the
public demo bundle. Alert queries consume p95/p99 thresholds already calculated
from training demand; they never derive thresholds from holdout outcomes.

```bash
python -m electricity_demand.sql_analysis --query all --rows 12
jupyter lab notebooks/sql_model_error_analysis.ipynb
```

The [SQL analysis notebook](notebooks/sql_model_error_analysis.ipynb) adds
plots and interpretation while executing the same shared query files.

## Reproduce

1. Download `DAYTON_hourly.csv` from the
   [Kaggle Hourly Energy Consumption dataset](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption/data).
2. Place it at `data/raw/load/DAYTON_hourly.csv`.
3. Install and run the commands below in order.

```bash
python -m pip install -e ".[analysis,dev]"
python -m electricity_demand.data_pipeline build --config configs/dayton_data.yaml
python -m electricity_demand.modeling_pipeline run --config configs/dayton_features.yaml
python -m electricity_demand.final_xgboost_pipeline run --config configs/dayton_xgboost.yaml
python -m electricity_demand.error_analysis_pipeline run --config configs/dayton_evaluation.yaml
python -m pytest
```

The separate no-weather challenge is optional:

```bash
python -m electricity_demand.simple_no_weather
```

Weather responses are cached by year under `data/cache/weather/`. Full training
is intentionally offline and can be slow. Generated datasets, models, and full
evaluation artifacts are excluded from git. Historical weather is retrieved
from the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
using its consistent ERA5 reanalysis option.

## Leakage Controls

- Train, validation, and test periods are chronological.
- Target timestamps must remain inside the origin row's split.
- Targets and calendar lags use timestamps, not row offsets.
- Missing or duplicated target hours are invalid, not filled.
- Load is never forward-filled.
- Feature selection and hyperparameter search use train/validation only.
- P95 and p99 alert thresholds use training demand only.
- Weather features come from the forecast-origin hour; no future weather is used.

The test period is not a pristine one-time benchmark. It was reused during
post-hoc comparisons and dashboard development. These numbers describe this
case study, but a stronger claim requires a new time period or rolling-origin
evaluation.

## Limitations

- Kaggle timestamps contain no timezone metadata. The pipeline assumes Dayton
  local time (`America/New_York`), which is plausible but unverified.
- Repeated fall-back hours have no UTC offset or occurrence identifier. Both
  load rows receive the same local-hour weather match, and ambiguous clock-time
  targets and lags are excluded.
- ERA5 is retrospective reanalysis at one coordinate, not an operational
  weather forecast. A deployed system needs live observations and forecasts.
- One region and historical period cannot establish geographic or temporal
  generalization.
- XGBoost gain importance is model-specific, sensitive to correlated features,
  and not causal.
- Forecasts are point estimates without calibrated uncertainty intervals.
- H24 extreme-demand alerting is weak; p99 evaluation has only 14 positives.
- The dashboard reads saved holdout predictions. It does not run live inference.
- Committed demo predictions are derived holdout outputs, not independent
  validation or a substitute for the source data.

See [MODEL_CARD.md](MODEL_CARD.md) for the exact evaluation contract.

## Licensing

The Kaggle dataset page lists the load data as
[CC0: Public Domain](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption/data).
That permits the small derived dashboard artifacts included here. This
repository does not grant a separate source-code license. The code is public
for portfolio review, but reuse permission is not provided.

## Project Map

```text
configs/              Four runnable YAML configurations
data/demo/            Small dashboard artifacts
electricity_demand/   Data, feature, training, and evaluation code
notebooks/            EDA, model analysis, and DuckDB SQL examples
sql/                  Reusable DuckDB model-evaluation queries
tests/                Unit and integration tests
streamlit_app.py      Retrospective results dashboard
MODEL_CARD.md         Scope, metrics, and limitations
```

The seven notebooks follow the analysis from raw-load EDA through timestamp
auditing, final training, error analysis, and SQL. The runnable Python modules
are the source of truth; notebooks explain decisions and inspect artifacts.
