
import pandas as pd
import numpy as np

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("data/raw/student-por.csv", sep=";")

y = (df["G3"] < 10).astype(int)
X = df.drop(columns=["G3", "G2"])

numeric = X.select_dtypes(include=np.number).columns.tolist()
categorical = X.select_dtypes(exclude=np.number).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=42
)

results = []

for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    # Convert both signals into comparable percentile ranks
    rf_rank = pd.Series(probabilities).rank(pct=True).to_numpy()
    g1_rank = X_test["G1"].rank(pct=True, ascending=False).to_numpy()

    # Equal-weight hybrid score
    hybrid_score = (rf_rank + g1_rank) / 2

    strategies = {
        "Random Forest": probabilities,
        "G1-only": g1_rank,
        "Hybrid": hybrid_score
    }

    for name, scores in strategies.items():

        top20 = np.argsort(scores)[-20:]
        identified = int(y_test.iloc[top20].sum())

        results.append({
            "Fold": fold,
            "Strategy": name,
            "At_Risk_Identified": identified,
            "Precision_Top20": identified / 20,
            "Recall_Top20": identified / int(y_test.sum())
        })

results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/hybrid_evaluation_details.csv",
    index=False
)

summary = results_df.groupby("Strategy").agg({
    "At_Risk_Identified": "mean",
    "Precision_Top20": "mean",
    "Recall_Top20": "mean"
}).round(4)

summary.to_csv("outputs/hybrid_evaluation_summary.csv")

print("\nHYBRID MODEL EVALUATION")
print("25 evaluations (5 folds x 5 repeats)")
print(summary)
