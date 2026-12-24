-- Current correct checks after an error vs after a correct check.
-- Keep adjacent rows in the original TSV. A control or omission breaks the pair.
WITH pairs AS (
    SELECT b.subject, b.task, b.run, b.hard, b.false_proposal,
           b.ms, a.error AS prior_error
    FROM trials AS b
    JOIN trials AS a
      ON a.study = b.study AND a.source_file = b.source_file
     AND a.ordinal + 1 = b.ordinal AND a.source_line + 1 = b.source_line
    WHERE b.study = 'ds001486'
      AND b.role IN ('calibration', 'target')
      AND a.role IN ('calibration', 'target')
      AND b.error = 0
),
matched AS (
    SELECT *, AVG(CASE WHEN prior_error = 0 THEN ms END) OVER (
        PARTITION BY subject, task, run, hard, false_proposal
    ) AS reference_ms
    FROM pairs
)
SELECT subject, run, COUNT(*) AS matched_checks, AVG(ms - reference_ms) AS delta_ms
FROM matched
WHERE prior_error = 1 AND reference_ms IS NOT NULL
GROUP BY subject, run
ORDER BY subject, run;
