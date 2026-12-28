
import pandas as pd
import numpy as np

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

# Load original dataset
df = pd.read_csv("data/raw/student-por.csv", sep=";")

# Target: final grade below 10
y = (df["G3"] < 10).astype(int)

# Exclude final grade and target from predictors
X = df.drop(columns=["G3"])
X = X.drop(columns=["G2"])

# G1 is available in this early-warning scenario
X_g1 = X.copy()

# Identify numerical and categorical columns
numeric_features = X_g1.select_dtypes(include=np.number).columns.tolist()
categorical_features = X_g1.select_dtypes(
    exclude=np.number
).columns.tolist()

# Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

# Models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# Repeated stratified cross-validation
cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=42
)

results = []

for fold, (train_idx, test_idx) in enumerate(cv.split(X_g1, y), start=1):

    X_train = X_g1.iloc[train_idx]
    X_test = X_g1.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # G1-only baseline: lowest G1 scores ranked first
    g1_scores = X_test["G1"].to_numpy()
    top_g1 = np.argsort(g1_scores)[:20]
    g1_identified = int(y_test.iloc[top_g1].sum())

    results.append({
        "Fold": fold,
        "Strategy": "G1-only ranking",
        "ROC_AUC": np.nan,
        "PR_AUC": np.nan,
        "At_Risk_Identified_Top20": g1_identified,
        "Precision_Top20": g1_identified / 20,
        "Recall_Top20": g1_identified / int(y_test.sum())
    })

    for model_name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])

        pipeline.fit(X_train, y_train)

        probabilities = pipeline.predict_proba(X_test)[:, 1]

        # Rank students by predicted risk
        top20 = np.argsort(probabilities)[-20:]
        identified = int(y_test.iloc[top20].sum())

        results.append({
            "Fold": fold,
            "Strategy": model_name,
            "ROC_AUC": roc_auc_score(y_test, probabilities),
            "PR_AUC": average_precision_score(y_test, probabilities),
            "At_Risk_Identified_Top20": identified,
            "Precision_Top20": identified / 20,
            "Recall_Top20": identified / int(y_test.sum())
        })

# Save detailed results
results_df = pd.DataFrame(results)
results_df.to_csv(
    "outputs/repeated_evaluation_details.csv",
    index=False
)

# Calculate average performance
summary = results_df.groupby("Strategy").agg({
    "ROC_AUC": "mean",
    "PR_AUC": "mean",
    "At_Risk_Identified_Top20": "mean",
    "Precision_Top20": "mean",
    "Recall_Top20": "mean"
}).round(4)

summary.to_csv("outputs/repeated_evaluation_summary.csv")

print("\nREPEATED CROSS-VALIDATION RESULTS")
print("25 evaluations (5 folds x 5 repeats)")
print(summary)

print("\nFiles saved in outputs/")
