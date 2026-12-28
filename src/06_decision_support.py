
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load primary model
model = joblib.load(
    MODEL_DIR / "early_warning_g1_random_forest.joblib"
)

test_df = pd.read_csv(
    DATA_DIR / "early_warning_g1_test.csv"
)

X_test = test_df.drop(columns=["academic_risk"])
y_test = test_df["academic_risk"]

# Generate predictions
probabilities = model.predict_proba(X_test)[:, 1]

results = X_test.copy()
results["Actual_Risk"] = y_test.values
results["Risk_Probability"] = probabilities

# Risk classification
results["Risk_Level"] = pd.cut(
    probabilities,
    bins=[-0.001, 0.25, 0.47, 1.0],
    labels=["Low", "Medium", "High"]
)

# Intervention recommendation
def recommend_intervention(row):

    actions = []

    if row["G1"] < 10:
        actions.append("Subject-specific tutoring")

    if row["failures"] > 0:
        actions.append("Academic counselling")

    if row["studytime"] == 1:
        actions.append("Study-planning support")

    if row["absences"] > 10:
        actions.append("Attendance follow-up")

    if row["schoolsup"] == "yes":
        actions.append("Review existing support")

    if not actions:
        actions.append("Routine academic monitoring")

    return "; ".join(actions)


results["Recommended_Action"] = results.apply(
    recommend_intervention,
    axis=1
)

# Advisor priority ranking
results = results.sort_values(
    "Risk_Probability",
    ascending=False
).reset_index(drop=True)

results["Advisor_Rank"] = np.arange(1, len(results) + 1)

# Save decision support results
results.to_csv(
    OUTPUT_DIR / "advisor_risk_register.csv",
    index=False
)

# Advisor capacity evaluation
capacity = 20

top20 = results.head(capacity)

true_at_risk = int(y_test.sum())
identified = int(top20["Actual_Risk"].sum())

model_precision = precision_score(
    top20["Actual_Risk"],
    [1] * len(top20),
    zero_division=0
)

model_recall = identified / true_at_risk

# Baseline: rank by lowest G1
g1_ranked = test_df.sort_values(
    "G1",
    ascending=True
).head(capacity)

g1_identified = int(g1_ranked["academic_risk"].sum())

g1_precision = g1_identified / capacity
g1_recall = g1_identified / true_at_risk

# Random selection baseline: 1000 simulations
rng = np.random.default_rng(42)

random_recalls = []
random_precisions = []

for _ in range(1000):

    selected = rng.choice(
        len(test_df),
        size=capacity,
        replace=False
    )

    actual = y_test.iloc[selected]

    identified_random = int(actual.sum())

    random_recalls.append(
        identified_random / true_at_risk
    )

    random_precisions.append(
        identified_random / capacity
    )

random_recall = np.mean(random_recalls)
random_precision = np.mean(random_precisions)

# Results table
comparison = pd.DataFrame([
    {
        "Strategy": "EduRiskDSS Random Forest",
        "At_Risk_Identified": identified,
        "Precision": model_precision,
        "Recall": model_recall
    },
    {
        "Strategy": "G1-only ranking",
        "At_Risk_Identified": g1_identified,
        "Precision": g1_precision,
        "Recall": g1_recall
    },
    {
        "Strategy": "Random selection (1000 trials average)",
        "At_Risk_Identified": random_precision * capacity,
        "Precision": random_precision,
        "Recall": random_recall
    }
])

comparison.to_csv(
    OUTPUT_DIR / "advisor_capacity_evaluation.csv",
    index=False
)

print("\n========== EDURISK DSS DECISION SUPPORT ==========")

print("\nRisk Distribution:")
print(results["Risk_Level"].value_counts())

print("\nTop 20 Students:")
print(
    results[
        ["Advisor_Rank", "G1", "failures",
         "Risk_Probability", "Risk_Level",
         "Recommended_Action"]
    ].head(20).to_string(index=False)
)

print("\n========== ADVISOR CAPACITY EVALUATION ==========")
print("Total at-risk students:", true_at_risk)
print("Advisor capacity:", capacity)

print(comparison.to_string(index=False))

print("\nDecision Support Engine completed!")
print("Outputs saved in outputs/")
