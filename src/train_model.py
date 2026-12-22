
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "maternal_health_cleaned.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "maternal_risk_model.joblib"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Features and target
features = [
    "age",
    "systolicbp",
    "diastolicbp",
    "bs",
    "bodytemp",
    "heartrate"
]

X = df[features]
y = df["risklevel"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    min_samples_leaf=2
)

model.fit(X_train, y_train)

# Evaluate model on unseen test data
predictions = model.predict(X_test)

print("\nMODEL EVALUATION")
print("------------------------------")

print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("Balanced Accuracy:", round(
    balanced_accuracy_score(y_test, predictions), 4
))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=model.classes_))

# Feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

# Save model and feature information
joblib.dump(
    {
        "model": model,
        "features": features,
        "classes": list(model.classes_)
    },
    MODEL_PATH
)

print("\nModel saved successfully at:", MODEL_PATH)
