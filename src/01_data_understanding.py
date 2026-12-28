
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "student-por.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH, sep=";")

print("\n========== EDURISK DSS ==========")
print("DATASET LOADED SUCCESSFULLY")

# Basic information
print("\nDataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Target variable
df["academic_risk"] = np.where(df["G3"] < 10, 1, 0)

print("\nAcademic Risk Distribution:")
print(df["academic_risk"].value_counts())

print("\nRisk Percentage:")
print(
    df["academic_risk"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# Save cleaned copy for further analysis
df.to_csv(
    OUTPUT_DIR / "student_data_initial.csv",
    index=False
)

print("\nDataset validation completed!")
