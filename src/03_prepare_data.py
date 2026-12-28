
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "outputs" / "student_data_initial.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Create binary target
df["academic_risk"] = (df["G3"] < 10).astype(int)

# Target variable
y = df["academic_risk"]

# Exclude future information and target columns
excluded_columns = ["G2", "G3", "academic_risk"]

# Scenario 1: Include G1, exclude G2
X_early = df.drop(columns=excluded_columns)

# Scenario 2: Exclude both G1 and G2
X_strict = X_early.drop(columns=["G1"])

print("========== FEATURE PREPARATION ==========")

print("\nScenario 1 Features:", X_early.shape[1])
print("Scenario 2 Features:", X_strict.shape[1])

# Common stratified split for fair comparison
indices = df.index

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save scenario datasets
for name, X in [
    ("early_warning_g1", X_early),
    ("strict_early_warning", X_strict)
]:
    train_data = X.loc[train_idx].copy()
    test_data = X.loc[test_idx].copy()

    train_data["academic_risk"] = y.loc[train_idx]
    test_data["academic_risk"] = y.loc[test_idx]

    train_data.to_csv(
        OUTPUT_DIR / f"{name}_train.csv", index=False
    )

    test_data.to_csv(
        OUTPUT_DIR / f"{name}_test.csv", index=False
    )

    print(f"\n{name.upper()}")
    print("Training records:", len(train_data))
    print("Testing records:", len(test_data))
    print("Training risk rate:",
          round(train_data["academic_risk"].mean() * 100, 2), "%")
    print("Testing risk rate:",
          round(test_data["academic_risk"].mean() * 100, 2), "%")

print("\nFeature preparation completed successfully!")
print("Files saved in data/processed/")
