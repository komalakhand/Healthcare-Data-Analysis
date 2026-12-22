
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/Maternal Health Risk Data Set.csv")

df = pd.read_csv(DATA_PATH)

print("\n===== HEALTHCARE DATASET ANALYSIS =====")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\n===== ANALYSIS COMPLETED =====")
