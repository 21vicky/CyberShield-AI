import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 60)
print("       CYBERSHIELD AI - MODEL TRAINING")
print("=" * 60)

# 1. Load cleaned dataset
print("\n[1] Loading processed dataset...")

df = pd.read_csv(
    "data/processed_traffic.csv",
    low_memory=False
)

# 2. Prepare features and labels
print("\n[2] Preparing features...")

X = df.drop(columns=["Label"])
y = df["Label"].str.strip()

# Explicit label encoding
y = y.map({
    "BENIGN": 0,
    "DDoS": 1
})

if y.isnull().any():
    raise ValueError("Unexpected labels found in dataset!")

# Replace any remaining invalid values
X = X.replace([np.inf, -np.inf], np.nan)

if X.isnull().any().any():
    raise ValueError("Invalid feature values detected!")

feature_names = X.columns.tolist()

print("Features:", X.shape[1])
print("Samples:", X.shape[0])

# 3. Split dataset
print("\n[3] Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 4. Initialize Random Forest
print("\n[4] Initializing Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=2
)

# 5. Train model
print("\n[5] Training started...")
print("Please wait...")

model.fit(X_train, y_train)

print("Training completed!")

# 6. Predictions
print("\n[6] Evaluating model...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

# 7. Classification report
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "DDoS"],
        digits=4
    )
)

# 8. Confusion matrix
print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )
)

# 9. Save model and feature names
print("\n[7] Saving trained model...")

os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "feature_names": feature_names,
        "classes": ["BENIGN", "DDoS"]
    },
    "models/cybershield_model.joblib"
)

print("Model saved successfully!")

print("\n" + "=" * 60)
print("       CYBERSHIELD AI TRAINING COMPLETED")
print("=" * 60)
