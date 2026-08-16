SELECT
    horizon,
    EXTRACT(hour FROM target_timestamp)::INTEGER AS target_hour,
    COUNT(*) AS rows_evaluated,
    AVG(ABS(actual - prediction)) AS xgboost_mae,
    SQRT(AVG(POWER(actual - prediction, 2))) AS xgboost_rmse,
    AVG(prediction - actual) AS xgboost_bias,
    AVG(ABS(actual - persistence_prediction)) AS persistence_mae,
    100.0 * (
        AVG(ABS(actual - persistence_prediction))
        - AVG(ABS(actual - prediction))
    ) / NULLIF(AVG(ABS(actual - persistence_prediction)), 0) AS mae_improvement_pct
FROM forecast_errors
WHERE
    actual IS NOT NULL
    AND prediction IS NOT NULL
    AND persistence_prediction IS NOT NULL
GROUP BY horizon, target_hour
ORDER BY horizon, target_hour;
