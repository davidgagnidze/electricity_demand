WITH daily_errors AS (
    SELECT
        horizon,
        CAST(target_timestamp AS DATE) AS target_date,
        COUNT(*) AS rows_evaluated,
        MAX(actual) AS actual_daily_peak_mw,
        MAX(prediction) AS predicted_daily_peak_mw,
        AVG(ABS(actual - prediction)) AS xgboost_daily_mae,
        AVG(ABS(actual - persistence_prediction)) AS persistence_daily_mae
    FROM forecast_errors
    WHERE
        actual IS NOT NULL
        AND prediction IS NOT NULL
        AND persistence_prediction IS NOT NULL
    GROUP BY horizon, target_date
)
SELECT
    horizon,
    target_date,
    rows_evaluated,
    actual_daily_peak_mw,
    predicted_daily_peak_mw,
    xgboost_daily_mae,
    persistence_daily_mae,
    COUNT(*) OVER rolling_window AS days_in_window,
    AVG(xgboost_daily_mae) OVER rolling_window AS xgboost_rolling_30d_mae,
    AVG(persistence_daily_mae) OVER rolling_window AS persistence_rolling_30d_mae
FROM daily_errors
WINDOW rolling_window AS (
    PARTITION BY horizon
    ORDER BY target_date
    ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
)
ORDER BY horizon, target_date;
