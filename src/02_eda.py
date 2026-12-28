
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "outputs" / "student_data_initial.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("========== EDURISK DSS: EDA ==========")

# 1. Academic risk distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="academic_risk")
plt.title("Academic Risk Distribution")
plt.xlabel("Academic Risk (0 = Safe, 1 = At Risk)")
plt.ylabel("Number of Students")
plt.savefig(OUTPUT_DIR / "01_risk_distribution.png",
            bbox_inches="tight")
plt.show()

# 2. Final grade distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["G3"], bins=20, kde=True)
plt.title("Distribution of Final Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")
plt.savefig(OUTPUT_DIR / "02_final_grades.png",
            bbox_inches="tight")
plt.show()

# 3. Absences vs academic risk
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="academic_risk", y="absences")
plt.title("Absences vs Academic Risk")
plt.xlabel("Academic Risk (0 = Safe, 1 = At Risk)")
plt.ylabel("Number of Absences")
plt.savefig(OUTPUT_DIR / "03_absences_risk.png",
            bbox_inches="tight")
plt.show()

# 4. Previous failures vs academic risk
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="failures", hue="academic_risk")
plt.title("Previous Failures vs Academic Risk")
plt.xlabel("Number of Previous Failures")
plt.ylabel("Number of Students")
plt.savefig(OUTPUT_DIR / "04_failures_risk.png",
            bbox_inches="tight")
plt.show()

# 5. Study time vs academic risk
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="studytime", hue="academic_risk")
plt.title("Study Time vs Academic Risk")
plt.xlabel("Weekly Study Time Category")
plt.ylabel("Number of Students")
plt.savefig(OUTPUT_DIR / "05_studytime_risk.png",
            bbox_inches="tight")
plt.show()

# 6. Correlation heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 9))
sns.heatmap(numeric_df.corr(), annot=True,
            cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.savefig(OUTPUT_DIR / "06_correlation_heatmap.png",
            bbox_inches="tight")
plt.show()

# Academic risk summary
print("\nRisk Analysis by Group:")

for column in ["failures", "studytime", "absences"]:
    print(f"\n{column.upper()}")

    if column == "absences":
        df["absence_group"] = pd.cut(
            df["absences"],
            bins=[-1, 0, 5, 10, float("inf")],
            labels=["0", "1-5", "6-10", "Above 10"]
        )
        group_column = "absence_group"
    else:
        group_column = column

    print(
        df.groupby(group_column, observed=True)
        ["academic_risk"].mean().mul(100).round(2)
    )

print("\nEDA completed successfully!")
print("Six visualisations saved in outputs/")
