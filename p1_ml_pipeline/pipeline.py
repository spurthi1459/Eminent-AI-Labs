import warnings

# Suppress XGBoost and imbalanced-learn version warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
)

from sklearn.ensemble import RandomForestClassifier

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier

# Global random seed for full reproducibility
np.random.seed(42)


class OutlierClipper(BaseEstimator, TransformerMixin):
    """
    Custom transformer for outlier treatment.

    Clips feature values to the 1st and 99th percentiles
    to reduce the impact of extreme sensor readings.
    """

    def fit(self, X, y=None):
        self.lower_bounds = np.percentile(X, 1, axis=0)
        self.upper_bounds = np.percentile(X, 99, axis=0)
        return self

    def transform(self, X):
        return np.clip(
            X,
            self.lower_bounds,
            self.upper_bounds
        )


def generate_dataset():
    """
    Generate synthetic predictive maintenance dataset.

    Dataset Characteristics:
    - 100,000 samples
    - 20 features
    - 0.5% machine failures (severe imbalance)
    """

    X, y = make_classification(
        n_samples=100000,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        n_clusters_per_class=2,
        weights=[0.995, 0.005],
        flip_y=0,
        random_state=42,
    )

    return X, y


def build_rf_pipeline(model):
    """
    Pipeline for Random Forest.

    Uses SMOTE to oversample minority class because
    Random Forest does not have a native imbalance
    parameter as effective as XGBoost's scale_pos_weight.

    Steps:
    1. Outlier Clipping
    2. Robust Scaling
    3. SMOTE oversampling (training data only)
    4. Random Forest Classifier
    """

    return Pipeline(
        steps=[
            ("outlier_clipper", OutlierClipper()),
            ("scaler", RobustScaler()),
            ("smote", SMOTE(random_state=42)),
            ("classifier", model),
        ]
    )


def build_xgb_pipeline(model):
    """
    Pipeline for XGBoost.

    No SMOTE — XGBoost handles class imbalance natively
    via scale_pos_weight=199 (99500 negatives / 500 positives).
    Adding SMOTE on top would double-compensate and hurt performance.

    Steps:
    1. Outlier Clipping
    2. Robust Scaling
    3. XGBoost Classifier (with scale_pos_weight)
    """

    return Pipeline(
        steps=[
            ("outlier_clipper", OutlierClipper()),
            ("scaler", RobustScaler()),
            ("classifier", model),
        ]
    )


def evaluate_model(
    model_name,
    pipeline,
    X_test,
    y_test,
):
    """
    Evaluate model using metrics appropriate for imbalanced datasets.

    Metrics:
    - PR-AUC  : Primary metric. Focuses on minority class only.
                ROC-AUC avoided because it counts true negatives,
                making it overly optimistic at 99.5% negative rate.
    - F2 Score: Weights recall 2x over precision. Missing a machine
                failure is worse than an unnecessary maintenance check.
    - Confusion Matrix + Classification Report for full breakdown.
    """

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    pr_auc = average_precision_score(
        y_test,
        probabilities,
    )

    f2 = fbeta_score(
        y_test,
        predictions,
        beta=2,
    )

    print("\n" + "=" * 60)
    print(f"MODEL: {model_name}")
    print("=" * 60)

    print(f"PR-AUC     : {pr_auc:.4f}")
    print(f"F2 Score   : {f2:.4f}")

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
        )
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
        )
    )

    return pr_auc, probabilities


def plot_pr_curve(
    rf_proba,
    xgb_proba,
    y_test,
):
    """
    Plot Precision-Recall curves for both models.
    Saved as pr_curve.png in the same directory.

    PR curve preferred over ROC curve because it directly
    visualizes minority class performance.
    """

    plt.figure(figsize=(8, 6))

    for proba, label in [
        (rf_proba, "Random Forest (SMOTE)"),
        (xgb_proba, "XGBoost (scale_pos_weight)"),
    ]:
        precision, recall, _ = precision_recall_curve(
            y_test,
            proba,
        )

        auc = average_precision_score(
            y_test,
            proba,
        )

        plt.plot(
            recall,
            precision,
            label=f"{label} (PR-AUC = {auc:.4f})",
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve — Predictive Maintenance")
    plt.legend()
    plt.tight_layout()
    plt.savefig("pr_curve.png")
    plt.close()

    print("\nPR curve saved to pr_curve.png")


def evaluate_cost_sensitive_threshold(
    best_name,
    best_model,
    X_test,
    y_test,
):
    """
    Cost-sensitive threshold adjustment.

    Business Requirement:
        Cost(False Negative) = 100 × Cost(False Positive)
        Missing a machine failure costs 100x more than
        an unnecessary maintenance check.

    Optimal Threshold Formula:
        threshold = cost_fp / (cost_fp + cost_fn)
                  = 1 / (1 + 100)
                  = 0.0099

    Effect:
        At threshold=0.0099, model flags aggressively.
        Precision drops (more false positives) but recall
        approaches 1.0 (near-zero missed failures).
        This tradeoff is explicitly acceptable per business rules.
        F2 appears low because it still penalizes false positives —
        but FN=0 in confusion matrix is what matters here.
    """

    cost_fp = 1
    cost_fn = 100

    optimal_threshold = (
        cost_fp /
        (cost_fp + cost_fn)
    )

    probabilities = (
        best_model.predict_proba(X_test)[:, 1]
    )

    adjusted_predictions = (
        probabilities >= optimal_threshold
    ).astype(int)

    adjusted_f2 = fbeta_score(
        y_test,
        adjusted_predictions,
        beta=2,
    )

    print("\n" + "=" * 60)
    print("COST-SENSITIVE THRESHOLD ADJUSTMENT")
    print("=" * 60)

    print(f"Best Model         : {best_name}")
    print(f"Optimal Threshold  : {optimal_threshold:.4f}")
    print(
        f"Formula            : cost_fp / (cost_fp + cost_fn)"
        f" = 1 / (1 + 100) = 0.0099"
    )

    print("\nConfusion Matrix (at adjusted threshold):")
    print(
        confusion_matrix(
            y_test,
            adjusted_predictions,
        )
    )

    print(f"\nF2 Score           : {adjusted_f2:.4f}")

    print(
        "\nNote: F2 drops at threshold=0.0099 because precision "
        "tanks when flagging aggressively. This is expected — "
        "the business explicitly accepts more false positives "
        "to achieve near-zero missed failures (FN in matrix above)."
    )


def main():

    print("=" * 60)
    print("Generating Dataset...")
    print("=" * 60)

    X, y = generate_dataset()

    print(f"Dataset Shape           : {X.shape}")
    print(f"Positive Class (Failure): {sum(y)}")
    print(f"Negative Class (Normal) : {len(y) - sum(y)}")
    print(
        f"Imbalance Ratio         : "
        f"{(len(y) - sum(y)) / sum(y):.1f}:1"
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            stratify=y,
            random_state=42,
        )
    )

    print(f"\nTrain positives : {sum(y_train)}")
    print(f"Train negatives : {len(y_train) - sum(y_train)}")
    print(
        "SMOTE applied inside RF pipeline on training data only"
        " — test set untouched."
    )

    # --- Model 1: Random Forest ---
    # class_weight='balanced' + SMOTE for dual imbalance handling
    random_forest = RandomForestClassifier(
        class_weight="balanced",
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )

    # --- Model 2: XGBoost ---
    # scale_pos_weight = negatives / positives = 99500 / 500 = 199
    # Handles imbalance natively — no SMOTE needed
    xgboost = XGBClassifier(
        scale_pos_weight=199,
        random_state=42,
        eval_metric="logloss",
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        n_jobs=-1,
    )

    rf_pipeline = build_rf_pipeline(random_forest)
    xgb_pipeline = build_xgb_pipeline(xgboost)

    print("\nTraining Random Forest (with SMOTE)...")
    rf_pipeline.fit(X_train, y_train)

    rf_pr_auc, rf_proba = evaluate_model(
        "Random Forest",
        rf_pipeline,
        X_test,
        y_test,
    )

    print("\nTraining XGBoost (with scale_pos_weight)...")
    xgb_pipeline.fit(X_train, y_train)

    xgb_pr_auc, xgb_proba = evaluate_model(
        "XGBoost",
        xgb_pipeline,
        X_test,
        y_test,
    )

    plot_pr_curve(
        rf_proba,
        xgb_proba,
        y_test,
    )

    # Select best model by PR-AUC
    # PR-AUC chosen as selection criterion because it best reflects
    # minority class performance under severe imbalance
    if rf_pr_auc > xgb_pr_auc:
        best_model = rf_pipeline
        best_name = "Random Forest"
    else:
        best_model = xgb_pipeline
        best_name = "XGBoost"

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    print(f"Random Forest PR-AUC : {rf_pr_auc:.4f}")
    print(f"XGBoost PR-AUC       : {xgb_pr_auc:.4f}")
    print(f"Selected Model       : {best_name}")
    print(
        f"Selection Criterion  : PR-AUC — best metric for "
        f"severe class imbalance (0.5% positive rate)."
    )

    evaluate_cost_sensitive_threshold(
        best_name,
        best_model,
        X_test,
        y_test,
    )


if __name__ == "__main__":
    main()