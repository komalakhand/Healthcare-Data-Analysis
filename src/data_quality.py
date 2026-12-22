
import pandas as pd
import numpy as np
from pathlib import Path

# Load original dataset
DATA_PATH = Path("data/raw/Maternal Health Risk Data Set.csv")
df = pd.read_csv(DATA_PATH)

print("=" * 50)
print("MATERNAL HEALTH DATA QUALITY ASSESSMENT")
print("=" * 50)

# 1. Dataset dimensions
print("\n1. Dataset Dimensions")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. Missing value analysis
print("\n2. Missing Value Analysis")
missing = df.isnull().sum()
print(missing)

# 3. Duplicate analysis
print("\n3. Duplicate Analysis")
print("Total duplicates:", df.duplicated().sum())

# 4. Unique values
print("\n4. Unique Values in Each Column")
for column in df.columns:
    print(column, ":", df[column].nunique())

# 5. Risk level distribution
print("\n5. Risk Level Distribution")
print(df["RiskLevel"].value_counts())

# 6. Numerical range analysis
print("\n6. Numerical Range Analysis")
print(df.describe().T)

# 7. Invalid value checks
print("\n7. Basic Validation Checks")

for column in ["Age", "SystolicBP", "DiastolicBP",
               "BS", "BodyTemp", "HeartRate"]:

    print(f"{column}:")
    print("  Minimum:", df[column].min())
    print("  Maximum:", df[column].max())

# 8. Dataset summary
print("\n8. Data Quality Summary")
print("Missing cells:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Infinite values:", np.isinf(df.select_dtypes(include="number")).sum().sum())

print("\nASSESSMENT COMPLETED")
