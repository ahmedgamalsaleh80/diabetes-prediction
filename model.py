"""
model.py
--------
Central orchestrator that ties together all ML components:
    - Preprocessing
    - K-Means (risk clustering)
    - DBSCAN  (outlier detection)
    - SVM     (diabetes classification)
    - Evaluation metrics (from scratch)

This is the single entry point used by app.py (Streamlit UI).
"""

import numpy as np
import pandas as pd

from preprocessing import preprocess_pipeline, preprocess_single, FEATURE_COLS
from kmeans import KMeans
from dbscan import DBSCAN
from svm import LinearSVM


# ─────────────────────────────────────────────
# Evaluation Metrics (all from scratch)
# ─────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute Accuracy, Precision, Recall, F1-Score from scratch.

    Confusion matrix basics:
        TP = predicted 1, actual 1
        TN = predicted 0, actual 0
        FP = predicted 1, actual 0
        FN = predicted 0, actual 1
    """
    TP = np.sum((y_pred == 1) & (y_true == 1))
    TN = np.sum((y_pred == 0) & (y_true == 0))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))

    accuracy  = (TP + TN) / (TP + TN + FP + FN + 1e-10)
    precision = TP / (TP + FP + 1e-10)
    recall    = TP / (TP + FN + 1e-10)
    f1        = 2 * precision * recall / (precision + recall + 1e-10)

    return {
        "Accuracy" : round(float(accuracy),  4),
        "Precision": round(float(precision), 4),
        "Recall"   : round(float(recall),    4),
        "F1-Score" : round(float(f1),        4),
        "TP": int(TP), "TN": int(TN),
        "FP": int(FP), "FN": int(FN)
    }


# ─────────────────────────────────────────────
# DiabetesModel — main class
# ─────────────────────────────────────────────

class DiabetesModel:
    def __init__(self):
        self.svm     = LinearSVM(learning_rate=0.0001, lambda_reg=0.001, n_epochs=2000)
        self.kmeans  = KMeans(k=3, max_iters=100)
        self.dbscan  = DBSCAN(eps=2.0, min_samples=5)
        self.mean    = None   # Normalization mean (fitted on train data)
        self.std     = None   # Normalization std  (fitted on train data)
        self.metrics = {}     # Evaluation results
        self.is_trained = False

    def train(self, data_path: str = "data/diabetes.csv"):
        """
        Full training pipeline:
            1. Preprocess data
            2. Train SVM
            3. Fit K-Means for risk clustering
            4. Fit DBSCAN for outlier detection
            5. Evaluate on test set
        """
        print("=" * 50)
        print("  DIABETES PREDICTION SYSTEM — TRAINING")
        print("=" * 50)

        # ── 1. Preprocess ──────────────────────────────
        print("\n[1/4] Preprocessing data...")
        X_train, X_test, y_train, y_test, self.mean, self.std = \
            preprocess_pipeline(data_path)
        print(f"      Train: {X_train.shape}, Test: {X_test.shape}")

        # ── 2. Train SVM ───────────────────────────────
        print("\n[2/4] Training Linear SVM...")
        self.svm.fit(X_train, y_train)
        print("      SVM training complete.")

        # ── 3. K-Means clustering ──────────────────────
        print("\n[3/4] Fitting K-Means (k=3 risk clusters)...")
        self.kmeans.fit(X_train)
        risk_labels = self.kmeans.predict_risk(X_train)
        from collections import Counter
        dist = Counter(risk_labels)
        print(f"      Cluster distribution: {dict(dist)}")

        # ── 4. DBSCAN outlier detection ────────────────
        print("\n[4/4] Fitting DBSCAN (outlier detection)...")
        self.dbscan.fit(X_train)
        print(f"      Outliers detected: {self.dbscan.outlier_count()} "
              f"({self.dbscan.outlier_ratio()*100:.1f}%)")

        # ── 5. Evaluate ────────────────────────────────
        y_pred = self.svm.predict(X_test)
        self.metrics = compute_metrics(y_test, y_pred)

        print("\n" + "=" * 50)
        print("  EVALUATION RESULTS (Test Set)")
        print("=" * 50)
        for name, val in self.metrics.items():
            if name not in ("TP", "TN", "FP", "FN"):
                print(f"  {name:<12}: {val:.4f}")
        print(f"\n  Confusion Matrix:")
        print(f"    TP={self.metrics['TP']}, TN={self.metrics['TN']}, "
              f"FP={self.metrics['FP']}, FN={self.metrics['FN']}")
        print("=" * 50)

        self.is_trained = True
        return self.metrics

    def predict(self, feature_values: list) -> dict:
        """
        Predict for a single patient.

        Args:
            feature_values: list of 8 values in FEATURE_COLS order

        Returns:
            dict with keys:
                - prediction  : 0 or 1
                - label       : "Diabetic" or "Non-Diabetic"
                - risk_level  : "Low Risk" / "Medium Risk" / "High Risk"
                - is_outlier  : True / False
                - confidence  : raw SVM score (higher = more confident diabetic)
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        # Normalize input
        x_norm = preprocess_single(feature_values, self.mean, self.std)

        # SVM prediction
        pred = self.svm.predict_single(x_norm)
        score = self.svm.decision_score(x_norm)

        # K-Means risk level
        risk = self.kmeans.predict_single(x_norm)

        # DBSCAN outlier check
        outlier = self.dbscan.is_outlier_single(x_norm)

        return {
            "prediction" : pred,
            "label"      : "Diabetic" if pred == 1 else "Non-Diabetic",
            "risk_level" : risk,
            "is_outlier" : outlier,
            "confidence" : round(score, 4)
        }

    def get_feature_importance(self) -> dict:
        """
        Return SVM weights as a proxy for feature importance.
        Larger |weight| = more important feature.
        """
        if self.svm.w is None:
            return {}
        return {
            feat: round(float(w), 4)
            for feat, w in zip(FEATURE_COLS, self.svm.w)
        }


# ─────────────────────────────────────────────
# Quick test when run directly
# ─────────────────────────────────────────────

if __name__ == "__main__":
    model = DiabetesModel()
    metrics = model.train("data/diabetes.csv")

    # Example prediction
    sample = [6, 148, 72, 35, 0, 33.6, 0.627, 50]   # classic PIMA example
    result = model.predict(sample)

    print("\nExample Prediction:")
    print(f"  Input   : {dict(zip(FEATURE_COLS, sample))}")
    print(f"  Result  : {result['label']}")
    print(f"  Risk    : {result['risk_level']}")
    print(f"  Outlier : {'Yes' if result['is_outlier'] else 'No'}")

    print("\nFeature Importances (SVM weights):")
    for feat, w in model.get_feature_importance().items():
        bar = "█" * int(abs(w) * 10)
        sign = "+" if w > 0 else "-"
        print(f"  {feat:<30} {sign}{abs(w):.4f}  {bar}")
