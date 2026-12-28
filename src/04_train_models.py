
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    fbeta_score
)

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

SCENARIOS = {
    "early_warning_g1": "Early Warning (G1 included)",
    "strict_early_warning": "Strict Early Warning (G1 excluded)"
}

MODELS = {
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

results = []

print("========== EDURISK DSS: MODEL TRAINING ==========")

for scenario, scenario_name in SCENARIOS.items():

    print(f"\n\nSCENARIO: {scenario_name}")

    train_df = pd.read_csv(
        DATA_DIR / f"{scenario}_train.csv"
    )

    test_df = pd.read_csv(
        DATA_DIR / f"{scenario}_test.csv"
    )

    X_train = train_df.drop(columns=["academic_risk"])
    y_train = train_df["academic_risk"]

    X_test = test_df.drop(columns=["academic_risk"])
    y_test = test_df["academic_risk"]

    # Identify column types
    categorical_features = X_train.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    numerical_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    for model_name, classifier in MODELS.items():

        print(f"\nTraining: {model_name}")

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("classifier", classifier)
        ])

        # Out-of-fold probabilities for threshold selection
        cv_probabilities = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=5,
            method="predict_proba",
            n_jobs=1
        )[:, 1]

        # Select threshold using training data only.
        thresholds = np.arange(0.10, 0.81, 0.01)

        threshold_scores = []

        for threshold in thresholds:
            predictions = (
                cv_probabilities >= threshold
            ).astype(int)

            score = fbeta_score(
                y_train,
                predictions,
                beta=2,
                zero_division=0
            )

            threshold_scores.append(score)

        best_index = np.argmax(threshold_scores)
        best_threshold = thresholds[best_index]

        # Train final model on complete training dataset
        pipeline.fit(X_train, y_train)

        # Evaluate on untouched test dataset
        test_probabilities = pipeline.predict_proba(X_test)[:, 1]

        test_predictions = (
            test_probabilities >= best_threshold
        ).astype(int)

        accuracy = accuracy_score(y_test, test_predictions)
        precision = precision_score(
            y_test, test_predictions, zero_division=0
        )
        recall = recall_score(
            y_test, test_predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, test_predictions, zero_division=0
        )
        roc_auc = roc_auc_score(y_test, test_probabilities)

        print("Selected threshold:", round(best_threshold, 2))
        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1 Score:", round(f1, 4))
        print("ROC-AUC:", round(roc_auc, 4))

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, test_predictions))

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                test_predictions,
                zero_division=0
            )
        )

        # Save model
        model_filename = (
            f"{scenario}_{model_name.lower().replace(' ', '_')}.joblib"
        )

        joblib.dump(
            pipeline,
            MODEL_DIR / model_filename
        )

        results.append({
            "Scenario": scenario_name,
            "Model": model_name,
            "Threshold": round(best_threshold, 2),
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1 Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4)
        })

# Save comparison results
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nAll four models trained successfully!")
print("Models saved in models/")
print("Comparison saved in outputs/model_comparison.csv")
