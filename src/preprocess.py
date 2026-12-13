
import pandas as pd
import numpy as np

DATA_PATH = "data/network_traffic.csv"
OUTPUT_PATH = "data/processed_traffic.csv"

print("=" * 55)
print("       CYBERSHIELD AI - DATA CLEANING")
print("=" * 55)

# 1. Load dataset
print("\n[1] Loading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)
df.columns = df.columns.str.strip()

print("Original shape:", df.shape)

# 2. Clean labels
df["Label"] = df["Label"].astype(str).str.strip()

# 3. Convert feature columns to numeric
feature_cols = [col for col in df.columns if col != "Label"]

for col in feature_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 4. Replace infinite values
print("\n[2] Handling infinite values...")

numeric_cols = df.select_dtypes(include=np.number).columns

df[numeric_cols] = df[numeric_cols].replace(
    [np.inf, -np.inf], np.nan
)

# 5. Remove missing values
print("\n[3] Removing missing values...")

missing_before = df.isnull().sum().sum()
df.dropna(inplace=True)

print("Missing values before:", missing_before)
print("Rows remaining:", len(df))

# 6. Remove duplicate rows
print("\n[4] Removing duplicate records...")

duplicates = df.duplicated().sum()
df.drop_duplicates(inplace=True)

print("Duplicates removed:", duplicates)

# 7. Reduce memory usage
print("\n[5] Optimizing data types...")

df[feature_cols] = df[feature_cols].astype("float32")

# 8. Save cleaned dataset
print("\n[6] Saving processed dataset...")

df.to_csv(OUTPUT_PATH, index=False)

# 9. Final report
print("\n" + "=" * 55)
print("       CLEANING SUMMARY")
print("=" * 55)

print("Final records:", len(df))
print("Total features:", len(feature_cols))
print("Remaining missing values:", df.isnull().sum().sum())
print("Remaining duplicates:", df.duplicated().sum())
print("Remaining infinite values:",
      np.isinf(df[feature_cols].to_numpy()).sum())

print("\nFinal attack distribution:")
print(df["Label"].value_counts())

print("\nSaved to:", OUTPUT_PATH)

print("\nCYBERSHIELD AI DATA CLEANING COMPLETED!")
