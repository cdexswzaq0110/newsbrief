SELECT CAST(created AS DATE) AS day, version, desk, count(*) AS requests,
       quantile_cont(latency_ms, 0.50) AS p50_ms,
       quantile_cont(latency_ms, 0.95) AS p95_ms,
       avg((n_points = 0)::int) AS empty_rate, avg(similarity) AS mean_top_similarity,
       count(action) AS reviewed, avg((action = '採用')::int) AS adoption_rate,
       avg((action = '修改後採用')::int) AS revision_rate,
       avg((action = '不採用')::int) AS rejection_rate
FROM queries
GROUP BY ALL ORDER BY day DESC, version, desk;
