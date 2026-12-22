
-- 1. Total number of records
SELECT COUNT(*) AS total_records
FROM maternal_health;

-- 2. Risk level distribution
SELECT risklevel, COUNT(*) AS total_patients
FROM maternal_health
GROUP BY risklevel;

-- 3. Average age by risk level
SELECT risklevel, ROUND(AVG(age), 2) AS average_age
FROM maternal_health
GROUP BY risklevel;

-- 4. Average blood pressure by risk level
SELECT risklevel,
       ROUND(AVG(systolicbp), 2) AS avg_systolic_bp,
       ROUND(AVG(diastolicbp), 2) AS avg_diastolic_bp
FROM maternal_health
GROUP BY risklevel;

-- 5. Average blood sugar by risk level
SELECT risklevel, ROUND(AVG(bs), 2) AS average_blood_sugar
FROM maternal_health
GROUP BY risklevel;

-- 6. Highest and lowest age
SELECT MIN(age) AS minimum_age,
       MAX(age) AS maximum_age
FROM maternal_health;

-- 7. Records with high risk category
SELECT *
FROM maternal_health
WHERE risklevel = 'High Risk';
