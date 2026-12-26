-- 同一條線索可能重跑很多次，只看每條線索在每種模式下最新的一次
WITH latest AS (
  SELECT *
  FROM tracking.runs
  QUALIFY ROW_NUMBER() OVER (PARTITION BY lead, mode ORDER BY created_at DESC) = 1
)
SELECT
  mode,
  desk,
  COUNT(*) AS leads,
  ROUND(AVG(seconds), 2) AS avg_seconds,
  SUM(n_dropped) AS dropped_sentences,
  COUNT(*) FILTER (WHERE editor_action = '採用') AS adopted,
  COUNT(editor_action) AS reviewed
FROM latest
GROUP BY mode, desk
ORDER BY leads DESC, mode, desk;
