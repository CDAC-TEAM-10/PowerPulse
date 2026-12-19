from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(ROOT / "data/raw/train.csv")
test = pd.read_csv(ROOT / "data/raw/test.csv")
sample = pd.read_csv(ROOT / "data/raw/sample_submission.csv")

print("\n--- DATASET SHAPES ---")
print("Train:", train.shape)
print("Test:", test.shape)
print("Sample submission:", sample.shape)

print("\n--- COLUMN NAMES ---")
print(train.columns.tolist())

print("\n--- DATA TYPES ---")
print(train.dtypes)

print("\n--- MISSING VALUES ---")
print(train.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print(train.duplicated().sum())

print("\n--- NUMERICAL SUMMARY ---")
print(train.describe().T.to_string())

print("\n--- CATEGORICAL VALUES ---")
for col in train.select_dtypes(include=["object", "category"]).columns:
    print(f"\n{col}:")
    print(train[col].unique())

print("\n--- CLASS DISTRIBUTION ---")
print(train["peak_overload"].value_counts())

print("\n--- TEST COLUMNS ---")
print(test.columns.tolist())

print("\n--- SAMPLE SUBMISSION ---")
print(sample.head())
