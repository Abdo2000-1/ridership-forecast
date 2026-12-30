-- At the start of hour t, the latest observable count is t-1.
-- Use clock-time offsets because the source omits some hours.
WITH hourly AS (
    SELECT dteday::DATE + hr::INTEGER * INTERVAL '1 hour' AS ts,
           cnt::INTEGER AS rides, workingday, holiday, temp, hum, weathersit
    FROM source
), history AS (
    SELECT ts, rides, workingday, holiday,
           avg(rides) OVER past AS recent_mean,
           count(*) OVER past AS recent_coverage
    FROM hourly
    WINDOW past AS (ORDER BY ts RANGE BETWEEN INTERVAL '24 hours' PRECEDING
                                           AND INTERVAL '1 hour' PRECEDING)
)
SELECT t.ts, t.rides, hour(t.ts) AS hr, dayofweek(t.ts) AS dow, month(t.ts) AS month,
       t.workingday, t.holiday, t.recent_mean, t.recent_coverage,
       h.rides AS lag_1, h.temp AS prev_temp, h.hum AS prev_humidity,
       h.weathersit AS prev_weather, d.rides AS lag_24, w.rides AS lag_168
FROM history t
LEFT JOIN hourly h ON h.ts = t.ts - INTERVAL '1 hour'
LEFT JOIN hourly d ON d.ts = t.ts - INTERVAL '24 hours'
LEFT JOIN hourly w ON w.ts = t.ts - INTERVAL '168 hours'
ORDER BY t.ts;
