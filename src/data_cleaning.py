
import pandas as pd
import numpy as np
from pathlib import Path

# File paths
RAW_PATH = Path("data/raw/Maternal Health Risk Data Set.csv")
CLEAN_PATH = Path("data/processed/maternal_health_cleaned.csv")

# Create output folder
CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)

# Load original dataset
df = pd.read_csv(RAW_PATH)

print("Original Dataset Shape:", df.shape)

# 1. Standardize column names
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# 2. Remove exact duplicate rows
duplicate_count = df.duplicated().sum()
print("Duplicate rows found:", duplicate_count)

df = df.drop_duplicates().copy()

# 3. Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# 4. Convert numerical columns
numeric_columns = [
    "age", "systolicbp", "diastolicbp",
    "bs", "bodytemp", "heartrate"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# 5. Standardize target labels
df["risklevel"] = (
    df["risklevel"]
    .astype("string")
    .str.strip()
    .str.title()
)

# 6. Check missing values again
print("\nMissing values after type conversion:")
print(df.isnull().sum())

# 7. Check invalid values
print("\nInvalid values report:")

print("Age <= 0:", (df["age"] <= 0).sum())
print("Systolic BP <= 0:", (df["systolicbp"] <= 0).sum())
print("Diastolic BP <= 0:", (df["diastolicbp"] <= 0).sum())
print("Heart rate <= 0:", (df["heartrate"] <= 0).sum())

# 8. Check risk categories
print("\nRisk categories:")
print(df["risklevel"].value_counts(dropna=False))

# 9. Save cleaned dataset
df.to_csv(CLEAN_PATH, index=False)

print("\nFinal Dataset Shape:", df.shape)
print("Cleaned dataset saved at:", CLEAN_PATH)
print("\nDATA CLEANING COMPLETED")
