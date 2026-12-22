
import pandas as pd
import sqlite3
from pathlib import Path

# Project paths
DATA_PATH = Path("data/processed/maternal_health_cleaned.csv")
DB_PATH = Path("data/maternal_health.db")

# Check dataset
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

# Create database folder if needed
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

# Connect to SQLite database
connection = sqlite3.connect(DB_PATH)

# Store dataset in SQL table
df.to_sql(
    "maternal_health",
    connection,
    if_exists="replace",
    index=False
)

# Verify database records
result = pd.read_sql_query(
    "SELECT * FROM maternal_health LIMIT 5",
    connection
)

print("DATABASE CREATED SUCCESSFULLY!")
print("\nFirst 5 records:")
print(result)

print("\nTotal records:", pd.read_sql_query(
    "SELECT COUNT(*) AS total FROM maternal_health",
    connection
).iloc[0, 0])

connection.close()

print("\nDatabase saved at:", DB_PATH)
