-- SQL queries (SQLite). Tables: weddings, venue_tier, state_region (see notebook for table creation)
-- Q1: Overall summary (aggregate functions)
SELECT COUNT(*) AS total_weddings,
       ROUND(AVG(Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(Guest_Count)) AS avg_guests,
       MIN(Total_Cost_INR) AS min_cost,
       MAX(Total_Cost_INR) AS max_cost
FROM weddings;

-- Q2: Premium vs Standard venue (JOIN + GROUP BY)
SELECT t.Tier,
       COUNT(*) AS weddings,
       ROUND(AVG(w.Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(w.Guest_Count)) AS avg_guests,
       ROUND(AVG(w.Cost_Per_Guest_INR)) AS cost_per_guest
FROM weddings w
JOIN venue_tier t ON w.Venue_Type = t.Venue_Type
GROUP BY t.Tier;

-- Q3: Average cost by venue (GROUP BY + HAVING + ORDER BY)
SELECT Venue_Type, COUNT(*) AS weddings, ROUND(AVG(Total_Cost_INR)) AS avg_cost
FROM weddings
GROUP BY Venue_Type
HAVING COUNT(*) >= 50
ORDER BY avg_cost DESC;

-- Q4: State ranking (JOIN + RANK window function)
SELECT RANK() OVER (ORDER BY AVG(w.Total_Cost_INR) DESC) AS rank_no,
       w.State, r.Region,
       COUNT(*) AS weddings,
       ROUND(AVG(w.Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(w.Guest_Count)) AS avg_guests
FROM weddings w
JOIN state_region r ON w.State = r.State
GROUP BY w.State, r.Region
ORDER BY rank_no;

-- Q5: Year-on-year change (CTE + LAG window function)
WITH yearly AS (
    SELECT Year, COUNT(*) AS weddings, AVG(Total_Cost_INR) AS avg_cost
    FROM weddings
    GROUP BY Year
)
SELECT Year, weddings, ROUND(avg_cost) AS avg_cost,
       ROUND(100.0 * (avg_cost - LAG(avg_cost) OVER (ORDER BY Year)) / LAG(avg_cost) OVER (ORDER BY Year), 1) AS change_pct
FROM yearly
ORDER BY Year;

-- Q6: Guest size bands (CASE)
SELECT CASE WHEN Guest_Count < 200 THEN '1) below 200'
            WHEN Guest_Count < 400 THEN '2) 200-399'
            WHEN Guest_Count < 600 THEN '3) 400-599'
            WHEN Guest_Count < 800 THEN '4) 600-799'
            ELSE '5) 800+' END AS guest_band,
       COUNT(*) AS weddings,
       ROUND(AVG(Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(Cost_Per_Guest_INR)) AS cost_per_guest
FROM weddings
GROUP BY guest_band
ORDER BY guest_band;

-- Q7: Profile of the top 10% most expensive weddings (NTILE + CTE)
WITH ranked AS (
    SELECT *, NTILE(10) OVER (ORDER BY Total_Cost_INR DESC) AS decile
    FROM weddings
)
SELECT CASE WHEN decile = 1 THEN 'Top 10%' ELSE 'Other 90%' END AS segment,
       COUNT(*) AS weddings,
       ROUND(AVG(Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(Guest_Count)) AS avg_guests,
       ROUND(100.0 * AVG(Venue_Type IN ('Resort', 'Heritage Palace', 'Beach Venue')), 1) AS pct_premium_venue,
       ROUND(100.0 * SUM(Total_Cost_INR) / (SELECT SUM(Total_Cost_INR) FROM weddings), 1) AS pct_of_total_spend
FROM ranked
GROUP BY segment;

-- Q8: Weekend vs weekday
SELECT CASE WHEN Day_of_Week IN ('Saturday', 'Sunday') THEN 'Weekend' ELSE 'Weekday' END AS day_type,
       COUNT(*) AS weddings,
       ROUND(AVG(Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(Guest_Count)) AS avg_guests
FROM weddings
GROUP BY day_type;

-- Q9: Where does the money go? (average of each cost component by tier, JOIN)
SELECT t.Tier,
       ROUND(AVG(w.Venue_Cost_INR)) AS venue,
       ROUND(AVG(w.Catering_Cost_INR)) AS catering,
       ROUND(AVG(w.Decor_Cost_INR)) AS decor,
       ROUND(AVG(w.Photography_Cost_INR)) AS photography,
       ROUND(AVG(w.Other_Cost_INR)) AS other
FROM weddings w
JOIN venue_tier t ON w.Venue_Type = t.Venue_Type
GROUP BY t.Tier;

-- Q10: Ceremony type and catering type combinations (subquery)
SELECT Ceremony_Type, Catering_Type, COUNT(*) AS weddings, ROUND(AVG(Cost_Per_Guest_INR)) AS cost_per_guest
FROM weddings
GROUP BY Ceremony_Type, Catering_Type
HAVING AVG(Cost_Per_Guest_INR) > (SELECT AVG(Cost_Per_Guest_INR) FROM weddings)
ORDER BY cost_per_guest DESC;

