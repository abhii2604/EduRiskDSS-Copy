
import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

print("========== EDURISK DSS: SHAP ANALYSIS ==========")

# Load primary Random Forest model
model = joblib.load(
    MODEL_DIR / "early_warning_g1_random_forest.joblib"
)

# Load test data
test_df = pd.read_csv(
    DATA_DIR / "early_warning_g1_test.csv"
)

X_test = test_df.drop(columns=["academic_risk"])

# Transform using the trained preprocessing pipeline
preprocessor = model.named_steps["preprocessing"]
classifier = model.named_steps["classifier"]

X_transformed = preprocessor.transform(X_test)

# Convert sparse matrix to dense if necessary
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=feature_names
)

# Calculate SHAP values
explainer = shap.TreeExplainer(classifier)

raw_shap_values = explainer.shap_values(
    X_transformed_df
)

# Handle different SHAP output formats
if isinstance(raw_shap_values, list):
    shap_values = raw_shap_values[1]
elif len(raw_shap_values.shape) == 3:
    shap_values = raw_shap_values[:, :, 1]
else:
    shap_values = raw_shap_values

# Global feature importance
importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": importance
}).sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "shap_feature_importance.csv",
    index=False
)

print("\nTOP 15 IMPORTANT FEATURES:")
print(importance_df.head(15).to_string(index=False))

# Global SHAP summary
shap.summary_plot(
    shap_values,
    X_transformed_df,
    show=False,
    max_display=15
)

plt.title("EduRiskDSS - SHAP Summary")
plt.savefig(
    OUTPUT_DIR / "07_shap_summary.png",
    bbox_inches="tight"
)
plt.close()

# Global SHAP bar chart
shap.summary_plot(
    shap_values,
    X_transformed_df,
    plot_type="bar",
    show=False,
    max_display=15
)

plt.title("EduRiskDSS - Global Feature Importance")

plt.savefig(
    OUTPUT_DIR / "08_shap_importance.png",
    bbox_inches="tight"
)
plt.close()

# Explain the highest-risk test student
probabilities = model.predict_proba(X_test)[:, 1]

student_index = int(np.argmax(probabilities))

student_shap = shap_values[student_index]

local_df = pd.DataFrame({
    "Feature": feature_names,
    "SHAP_Contribution": student_shap,
    "Absolute_Contribution": np.abs(student_shap)
}).sort_values(
    "Absolute_Contribution",
    ascending=False
)

local_df.to_csv(
    OUTPUT_DIR / "shap_student_explanation.csv",
    index=False
)

print("\nHIGHEST-RISK TEST STUDENT")
print("Predicted risk probability:",
      round(probabilities[student_index] * 100, 2), "%")

print("\nTOP CONTRIBUTING FEATURES:")
print(local_df.head(10).to_string(index=False))

print("\nSHAP ANALYSIS COMPLETED!")
print("Outputs saved in outputs/")
