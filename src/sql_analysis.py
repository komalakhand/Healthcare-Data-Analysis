
import sqlite3
from pathlib import Path

DB_PATH = Path("data/maternal_health.db")

connection = sqlite3.connect(DB_PATH)

queries = {
    "Risk Level Distribution": """
        SELECT risklevel, COUNT(*) AS total_patients
        FROM maternal_health
        GROUP BY risklevel
    """,

    "Average Age by Risk Level": """
        SELECT risklevel, ROUND(AVG(age), 2) AS average_age
        FROM maternal_health
        GROUP BY risklevel
    """,

    "Average Blood Pressure": """
        SELECT risklevel,
               ROUND(AVG(systolicbp), 2) AS avg_systolic_bp,
               ROUND(AVG(diastolicbp), 2) AS avg_diastolic_bp
        FROM maternal_health
        GROUP BY risklevel
    """,

    "Average Blood Sugar": """
        SELECT risklevel, ROUND(AVG(bs), 2) AS average_blood_sugar
        FROM maternal_health
        GROUP BY risklevel
    """
}

for title, query in queries.items():
    print("\n" + "=" * 45)
    print(title)
    print("=" * 45)

    cursor = connection.execute(query)

    for row in cursor.fetchall():
        print(row)

connection.close()
print("\nSQL ANALYSIS COMPLETED!")
