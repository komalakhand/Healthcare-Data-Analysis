
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "maternal_health.db"

DB_PATH.parent.mkdir(parents=True, exist_ok=True)

connection = sqlite3.connect(DB_PATH)

connection.execute("""
CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    age REAL NOT NULL,
    systolicbp REAL NOT NULL,
    diastolicbp REAL NOT NULL,
    bs REAL NOT NULL,
    bodytemp REAL NOT NULL,
    heartrate REAL NOT NULL,
    predicted_category TEXT NOT NULL,
    model_confidence REAL NOT NULL,
    alert_count INTEGER DEFAULT 0
)
""")

connection.commit()
connection.close()

print("Prediction history table created successfully!")
print("Database:", DB_PATH)
