
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# File paths
DATA_PATH = Path("data/processed/maternal_health_cleaned.csv")
OUTPUT_DIR = Path("reports/eda_charts")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("=" * 55)
print("MATERNAL HEALTHCARE - EXPLORATORY DATA ANALYSIS")
print("=" * 55)

# 1. Risk level distribution
print("\n1. Risk Level Distribution")
print(df["risklevel"].value_counts())

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="risklevel", order=["Low Risk", "Mid Risk", "High Risk"])
plt.title("Distribution of Maternal Health Risk Levels")
plt.xlabel("Risk Level")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "risk_distribution.png")
plt.show()

# 2. Age distribution
print("\n2. Age Statistics")
print(df["age"].describe())

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", bins=20, kde=True)
plt.title("Maternal Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "age_distribution.png")
plt.show()

# 3. Health indicators by risk category
health_columns = [
    "age", "systolicbp", "diastolicbp",
    "bs", "bodytemp", "heartrate"
]

print("\n3. Average Health Indicators by Risk Level")
print(df.groupby("risklevel")[health_columns].mean().round(2))

# 4. Blood pressure analysis
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="risklevel", y="systolicbp",
            order=["Low Risk", "Mid Risk", "High Risk"])
plt.title("Systolic Blood Pressure Across Risk Categories")
plt.xlabel("Risk Level")
plt.ylabel("Systolic Blood Pressure")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "blood_pressure_analysis.png")
plt.show()

# 5. Blood sugar analysis
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="risklevel", y="bs",
            order=["Low Risk", "Mid Risk", "High Risk"])
plt.title("Blood Sugar Across Risk Categories")
plt.xlabel("Risk Level")
plt.ylabel("Blood Sugar")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "blood_sugar_analysis.png")
plt.show()

# 6. Correlation analysis
correlation = df[health_columns].corr()

print("\n6. Correlation Matrix")
print(correlation.round(2))

plt.figure(figsize=(9, 6))
sns.heatmap(correlation, annot=True, cmap="coolwarm",
            fmt=".2f", linewidths=0.5)
plt.title("Correlation Between Maternal Health Indicators")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
plt.show()

# 7. Age and risk category analysis
print("\n7. Average Age by Risk Level")
print(df.groupby("risklevel")["age"].mean().round(2))

print("\nEDA COMPLETED SUCCESSFULLY")
print("Charts saved in:", OUTPUT_DIR)
