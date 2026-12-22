
import sqlite3
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

print("\n===================================")
print(" HEALTHCARE PROJECT HEALTH CHECK")
print("===================================\n")

checks_passed = 0
checks_failed = 0

def check(name, condition, details=""):

    global checks_passed, checks_failed

    if condition:
        print(f"PASS: {name}")
        if details:
            print(f"      {details}")
        checks_passed += 1
    else:
        print(f"FAIL: {name}")
        if details:
            print(f"      {details}")
        checks_failed += 1


# 1. Check project files

required_files = [
    "data/raw/Maternal Health Risk Data Set.csv",
    "data/processed/maternal_health_cleaned.csv",
    "data/maternal_health.db",
    "models/maternal_risk_model.joblib",
    "app/app.py",
    "app/prediction.py",
    "app/patient_records.py",
    "src/data_cleaning.py",
    "src/eda_analysis.py",
    "src/train_model.py",
    "src/generate_reports.py"
]

print("1. PROJECT FILE CHECK")

for file in required_files:

    path = BASE_DIR / file

    check(
        file,
        path.exists(),
        "File exists" if path.exists() else "File missing"
    )


# 2. Check cleaned dataset

print("\n2. DATASET CHECK")

data_path = BASE_DIR / "data" / "processed" / "maternal_health_cleaned.csv"

if data_path.exists():

    df = pd.read_csv(data_path)

    expected_columns = [
        "age",
        "systolicbp",
        "diastolicbp",
        "bs",
        "bodytemp",
        "heartrate",
        "risklevel"
    ]

    check(
        "Dataset columns",
        all(column in df.columns for column in expected_columns)
    )

    check(
        "Dataset records",
        len(df) > 0,
        f"Total records: {len(df)}"
    )

    check(
        "Missing values",
        df[expected_columns].isnull().sum().sum() == 0
    )

else:
    print("Dataset unavailable. Skipping dataset checks.")


# 3. Check database

print("\n3. DATABASE CHECK")

db_path = BASE_DIR / "data" / "maternal_health.db"

if db_path.exists():

    connection = sqlite3.connect(db_path)

    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table'",
        connection
    )["name"].tolist()

    for table in [
        "maternal_health",
        "prediction_history",
        "additional_records"
    ]:

        check(
            f"Database table: {table}",
            table in tables
        )

    connection.close()

else:
    print("Database unavailable.")


# 4. Check machine learning model

print("\n4. MACHINE LEARNING MODEL CHECK")

model_path = BASE_DIR / "models" / "maternal_risk_model.joblib"

if model_path.exists():

    try:

        saved = joblib.load(model_path)

        model = saved["model"]
        features = saved["features"]

        sample = pd.DataFrame(
            [[25, 120, 80, 6, 98.6, 76]],
            columns=features
        )

        prediction = model.predict(sample)

        check(
            "Model loading",
            model is not None
        )

        check(
            "Sample prediction",
            len(prediction) == 1,
            f"Model output: {prediction[0]}"
        )

    except Exception as error:

        check(
            "Model loading and prediction",
            False,
            str(error)
        )


# 5. Check generated reports

print("\n5. GENERATED REPORT CHECK")

report_dir = BASE_DIR / "reports" / "generated"

expected_reports = [
    "risk_category_report.csv",
    "health_indicator_summary.csv",
    "risk_wise_analysis.csv",
    "correlation_report.csv",
    "prediction_history_report.csv"
]

for report in expected_reports:

    path = report_dir / report

    check(
        report,
        path.exists()
    )


# FINAL SUMMARY

print("\n===================================")
print(" FINAL TEST SUMMARY")
print("===================================")

print("Tests passed:", checks_passed)
print("Tests failed:", checks_failed)

if checks_failed == 0:
    print("\nAll checks passed successfully!")

else:
    print("\nSome checks failed. Review the messages above.")

print("===================================\n")
