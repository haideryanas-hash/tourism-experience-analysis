-- ============================================================================
-- Analytical queries. Each block starts with "-- name: <id>" and is executed by
-- src/sql_analysis.py; results are written to reports/metrics/sql_results/<id>.csv
-- ============================================================================

-- name: q01_kpis
-- Headline KPIs of the cleaned warehouse
SELECT COUNT(*)                                   AS visits,
       COUNT(DISTINCT UserId)                     AS travellers,
       COUNT(DISTINCT AttractionId)               AS attractions,
       ROUND(AVG(Rating), 3)                      AS avg_rating,
       ROUND(100.0 * AVG(Rating >= 4), 1)         AS pct_rating_4plus,
       MIN(VisitYear) || '-' || MAX(VisitYear)    AS period
FROM fact_transaction;

-- name: q02_top_attractions
-- Most-visited attractions with satisfaction (min 100 visits)
SELECT a.Attraction, a.AttractionType, a.AttractionCity,
       COUNT(*)                         AS visits,
       ROUND(AVG(f.Rating), 2)          AS avg_rating,
       ROUND(100.0 * AVG(f.Rating <= 2), 1) AS pct_unhappy
FROM fact_transaction f
JOIN dim_attraction a USING (AttractionId)
GROUP BY a.AttractionId
HAVING COUNT(*) >= 100
ORDER BY visits DESC
LIMIT 10;

-- name: q03_underperformers
-- Popular attractions rated BELOW the overall average -> candidates for corrective action
WITH overall AS (SELECT AVG(Rating) AS mu FROM fact_transaction)
SELECT a.Attraction, a.AttractionType, COUNT(*) AS visits,
       ROUND(AVG(f.Rating), 2)                    AS avg_rating,
       ROUND(AVG(f.Rating) - o.mu, 2)             AS gap_vs_overall,
       ROUND(100.0 * AVG(f.Rating <= 2), 1)       AS pct_1_2_star
FROM fact_transaction f
JOIN dim_attraction a USING (AttractionId), overall o
GROUP BY a.AttractionId
HAVING COUNT(*) >= 500 AND AVG(f.Rating) < o.mu
ORDER BY gap_vs_overall;

-- name: q04_type_ranking
-- Attraction types ranked by satisfaction (window function RANK)
SELECT RANK() OVER (ORDER BY AVG(f.Rating) DESC) AS rnk,
       a.AttractionType, COUNT(*) AS visits, ROUND(AVG(f.Rating), 2) AS avg_rating
FROM fact_transaction f JOIN dim_attraction a USING (AttractionId)
GROUP BY a.AttractionType
ORDER BY rnk;

-- name: q05_mode_by_continent
-- Visit-mode mix per origin continent (share of that continent's visits)
SELECT u.Continent, f.VisitMode, COUNT(*) AS visits,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY u.Continent), 1) AS pct_of_continent
FROM fact_transaction f JOIN dim_user u USING (UserId)
GROUP BY u.Continent, f.VisitMode
ORDER BY u.Continent, visits DESC;

-- name: q06_seasonality
-- Monthly demand index (1.00 = average month) and family share
WITH m AS (
    SELECT VisitMonth, COUNT(*) AS visits,
           100.0 * AVG(VisitMode = 'Family')  AS pct_family,
           100.0 * AVG(VisitMode = 'Couples') AS pct_couples
    FROM fact_transaction GROUP BY VisitMonth)
SELECT VisitMonth, visits,
       ROUND(visits * 1.0 / AVG(visits) OVER (), 2) AS demand_index,
       ROUND(pct_family, 1) AS pct_family, ROUND(pct_couples, 1) AS pct_couples
FROM m ORDER BY VisitMonth;

-- name: q07_yearly_trend
-- Visits and satisfaction by year with year-over-year change (LAG)
WITH y AS (SELECT VisitYear, COUNT(*) AS visits, AVG(Rating) AS avg_rating
           FROM fact_transaction GROUP BY VisitYear)
SELECT VisitYear, visits,
       ROUND(100.0 * (visits - LAG(visits) OVER (ORDER BY VisitYear)) / LAG(visits) OVER (ORDER BY VisitYear), 1) AS visits_yoy_pct,
       ROUND(avg_rating, 3) AS avg_rating
FROM y ORDER BY VisitYear;

-- name: q08_top_origin_markets
-- Top origin countries, their satisfaction and their favourite attraction (CTE + ROW_NUMBER)
WITH country_attr AS (
    SELECT u.Country, a.Attraction, COUNT(*) AS n,
           ROW_NUMBER() OVER (PARTITION BY u.Country ORDER BY COUNT(*) DESC) AS rn
    FROM fact_transaction f JOIN dim_user u USING (UserId) JOIN dim_attraction a USING (AttractionId)
    GROUP BY u.Country, a.Attraction),
country_tot AS (
    SELECT u.Country, COUNT(*) AS visits, COUNT(DISTINCT f.UserId) AS travellers, ROUND(AVG(f.Rating), 2) AS avg_rating
    FROM fact_transaction f JOIN dim_user u USING (UserId) GROUP BY u.Country)
SELECT t.Country, t.travellers, t.visits, t.avg_rating, c.Attraction AS favourite_attraction
FROM country_tot t JOIN country_attr c ON c.Country = t.Country AND c.rn = 1
ORDER BY t.visits DESC LIMIT 10;

-- name: q09_repeat_travellers
-- How many travellers return, and do they rate differently from one-time visitors?
WITH per_user AS (SELECT UserId, COUNT(*) AS n, AVG(Rating) AS avg_rating FROM fact_transaction GROUP BY UserId)
SELECT CASE WHEN n = 1 THEN '1 visit' WHEN n = 2 THEN '2 visits' WHEN n <= 5 THEN '3-5 visits' ELSE '6+ visits' END AS bucket,
       COUNT(*) AS travellers, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct_travellers,
       ROUND(AVG(avg_rating), 2) AS avg_rating
FROM per_user GROUP BY bucket ORDER BY MIN(n);

-- name: q10_segments
-- Behavioural segments (from src/segmentation.py): size, satisfaction and main origin
SELECT s.SegmentName, COUNT(DISTINCT s.UserId) AS travellers,
       ROUND(100.0 * COUNT(DISTINCT s.UserId) / SUM(COUNT(DISTINCT s.UserId)) OVER (), 1) AS pct,
       COUNT(*) AS visits, ROUND(AVG(f.Rating), 2) AS avg_rating
FROM dim_user_segment s JOIN fact_transaction f USING (UserId)
GROUP BY s.SegmentName ORDER BY travellers DESC;

-- name: q11_destination_by_origin
-- Where do travellers from each continent go? (Bali / Yogyakarta / Malang)
SELECT u.Continent, a.AttractionCity, COUNT(*) AS visits,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY u.Continent), 1) AS pct
FROM fact_transaction f JOIN dim_user u USING (UserId) JOIN dim_attraction a USING (AttractionId)
GROUP BY u.Continent, a.AttractionCity ORDER BY u.Continent, visits DESC;
