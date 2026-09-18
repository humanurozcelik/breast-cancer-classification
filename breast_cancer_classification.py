"""
Breast Cancer Classification with Explainable Machine Learning

Educational biomedical data-science project using the Breast Cancer Wisconsin
(Diagnostic) dataset included with scikit-learn.

Workflow:
- stratified train/test split
- 5-fold cross-validated model comparison
- leakage-aware scaling inside scikit-learn Pipelines
- Logistic Regression hyperparameter tuning
- final hold-out evaluation
- SHAP-based interpretation

This project is not a clinically validated diagnostic system.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
OUTPUT_DIR = Path(__file__).resolve().parent


def load_dataset():
    """Load the scikit-learn Breast Cancer Wisconsin dataset as DataFrames."""
    dataset = load_breast_cancer(as_frame=True)

    X = dataset.data.copy()
    y = dataset.target.copy()

    print("--- Dataset ---")
    print(f"Samples: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print("Target mapping: 0 = malignant, 1 = benign")
    print(f"Missing values: {int(X.isna().sum().sum())}")

    return dataset, X, y


def build_models():
    """Create the candidate classifiers used for cross-validation."""
    logistic_regression = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(random_state=RANDOM_STATE),
            ),
        ]
    )

    random_forest = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
    )

    return {
        "Logistic Regression": logistic_regression,
        "SVM": svm,
        "Random Forest": random_forest,
    }


def compare_models(models, X_train, y_train, cv):
    """Compare candidate models using Macro F1 on the training set only."""
    print("\n--- 5-Fold Cross-Validation ---")

    results = {}

    for name, model in models.items():
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
        )

        results[name] = scores.mean()
        print(
            f"{name}: "
            f"Macro F1 = {scores.mean():.4f} "
            f"(std = {scores.std():.4f})"
        )

    return results


def tune_logistic_regression(X_train, y_train, cv):
    """Tune Logistic Regression without using the hold-out test set."""
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    param_grid = {
        "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "classifier__solver": ["liblinear", "lbfgs"],
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    print("\n--- Logistic Regression Grid Search ---")
    print("Best parameters:", search.best_params_)
    print(f"Best CV Macro F1: {search.best_score_:.4f}")

    return search.best_estimator_


def evaluate_holdout(model, X_test, y_test, target_names):
    """Evaluate the final model once on the untouched hold-out set."""
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")
    matrix = confusion_matrix(y_test, predictions)

    print("\n--- Hold-Out Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print("\nConfusion matrix:")
    print(matrix)
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=target_names,
        )
    )

    return predictions


def create_shap_plot(model, X_train, X_test):
    """Generate a SHAP summary plot for the fitted Logistic Regression model."""
    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["classifier"]

    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    explainer = shap.LinearExplainer(classifier, X_train_scaled)
    explanation = explainer(X_test_scaled)

    shap.summary_plot(
        explanation.values,
        X_test_scaled,
        feature_names=X_test_scaled.columns,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_summary_plot.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    print(
        "\nSHAP summary plot saved to:",
        OUTPUT_DIR / "shap_summary_plot.png",
    )


def main():
    dataset, X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\n--- Data Split ---")
    print(f"Training samples: {len(X_train)}")
    print(f"Hold-out samples: {len(X_test)}")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = build_models()
    compare_models(models, X_train, y_train, cv)

    best_model = tune_logistic_regression(
        X_train,
        y_train,
        cv,
    )

    evaluate_holdout(
        best_model,
        X_test,
        y_test,
        dataset.target_names,
    )

    create_shap_plot(
        best_model,
        X_train,
        X_test,
    )

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
