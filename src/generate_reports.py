
import pandas as pd
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "maternal_health_cleaned.csv"
DB_PATH = BASE_DIR / "data" / "maternal_health.db"
REPORT_DIR = BASE_DIR / "reports" / "generated"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)

# 1. Risk category report
risk_report = (
    df["risklevel"]
    .value_counts()
    .reset_index()
)

risk_report.columns = ["Risk Category", "Total Records"]

risk_report["Percentage"] = (
    risk_report["Total Records"] / len(df) * 100
).round(2)

risk_report.to_csv(
    REPORT_DIR / "risk_category_report.csv",
    index=False
)

# 2. Health indicator summary
health_report = df.describe().round(2)

health_report.to_csv(
    REPORT_DIR / "health_indicator_summary.csv"
)

# 3. Risk-wise average indicators
risk_analysis = (
    df.groupby("risklevel")[
        ["age", "systolicbp", "diastolicbp",
         "bs", "bodytemp", "heartrate"]
    ]
    .mean()
    .round(2)
)

risk_analysis.to_csv(
    REPORT_DIR / "risk_wise_analysis.csv"
)

# 4. Correlation report
correlation = (
    df.select_dtypes(include="number")
    .corr()
    .round(3)
)

correlation.to_csv(
    REPORT_DIR / "correlation_report.csv"
)

# 5. Database prediction history report
connection = sqlite3.connect(DB_PATH)

history = pd.read_sql_query(
    "SELECT * FROM prediction_history",
    connection
)

connection.close()

history.to_csv(
    REPORT_DIR / "prediction_history_report.csv",
    index=False
)

print("\nREPORT GENERATION COMPLETED!")
print("Generated reports:")

for file in REPORT_DIR.iterdir():
    if file.is_file():
        print("-", file.name)

print("\nReport folder:", REPORT_DIR)
