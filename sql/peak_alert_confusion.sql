WITH training_thresholds AS (
    SELECT threshold, load_mw
    FROM alert_thresholds
    WHERE scope = 'train' AND threshold IN ('p95', 'p99')
), labeled AS (
    SELECT
        e.horizon,
        t.threshold,
        e.actual >= t.load_mw AS actual_high,
        e.prediction >= t.load_mw AS predicted_high
    FROM forecast_errors AS e
    CROSS JOIN training_thresholds AS t
    WHERE e.actual IS NOT NULL AND e.prediction IS NOT NULL
), counts AS (
    SELECT
        horizon,
        threshold,
        COUNT(*) AS rows_evaluated,
        SUM(CASE WHEN actual_high AND predicted_high THEN 1 ELSE 0 END) AS true_positive,
        SUM(CASE WHEN NOT actual_high AND predicted_high THEN 1 ELSE 0 END) AS false_positive,
        SUM(CASE WHEN actual_high AND NOT predicted_high THEN 1 ELSE 0 END) AS false_negative,
        SUM(CASE WHEN NOT actual_high AND NOT predicted_high THEN 1 ELSE 0 END) AS true_negative
    FROM labeled
    GROUP BY horizon, threshold
)
SELECT
    horizon,
    threshold,
    rows_evaluated,
    true_positive,
    false_positive,
    false_negative,
    true_negative,
    COALESCE(
        true_positive * 1.0 / NULLIF(true_positive + false_positive, 0),
        0.0
    ) AS precision,
    COALESCE(
        true_positive * 1.0 / NULLIF(true_positive + false_negative, 0),
        0.0
    ) AS recall
FROM counts
ORDER BY horizon, threshold;
