"""
svm.py
------
Linear Support Vector Machine (SVM) implemented from scratch using NumPy only.

Uses:
    - Hinge Loss:     max(0, 1 - y * (w·x + b))
    - Gradient Descent for optimization
    - L2 Regularization to prevent overfitting
    - Class weighting to handle imbalanced data

Binary classification:
    Output:  1 = Diabetic
             0 = Non-Diabetic

Math:
    Objective:  minimize  (λ/2)||w||² + (1/n) Σ max(0, 1 - yᵢ(w·xᵢ + b))

    Gradients:
        If yᵢ(w·xᵢ + b) ≥ 1  (margin satisfied):
            ∂w = λ * w
            ∂b = 0
        Else (margin violated):
            ∂w = λ * w - yᵢ * xᵢ
            ∂b = -yᵢ
"""

import numpy as np


class LinearSVM:
    def __init__(self, learning_rate=0.0001, lambda_reg=0.001, n_epochs=2000):
        """
        learning_rate: step size for gradient descent
        lambda_reg   : regularization strength
        n_epochs     : number of passes over training data
        """
        self.lr = learning_rate
        self.lambda_reg = lambda_reg
        self.n_epochs = n_epochs
        self.w = None
        self.b = 0.0
        self.losses = []

    def _convert_labels(self, y: np.ndarray) -> np.ndarray:
        """Convert {0, 1} labels to {-1, +1} for SVM math."""
        return np.where(y == 0, -1, 1)

    def _hinge_loss(self, X: np.ndarray, y_svm: np.ndarray) -> float:
        """Compute average hinge loss: max(0, 1 - y*(w·x+b))"""
        margins = y_svm * (X @ self.w + self.b)
        hinge = np.maximum(0, 1 - margins)
        reg_term = (self.lambda_reg / 2) * np.dot(self.w, self.w)
        return reg_term + hinge.mean()

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train the SVM using gradient descent on hinge loss.
        Includes class weighting to handle class imbalance.
        """
        n_samples, n_features = X.shape
        y_svm = self._convert_labels(y)

        # Initialize weights to zeros
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.losses = []

        # Compute class weights to handle imbalance (more diabetic = higher weight)
        n_pos = np.sum(y_svm == 1)
        n_neg = np.sum(y_svm == -1)
        weight_pos = n_samples / (2 * n_pos + 1e-10)
        weight_neg = n_samples / (2 * n_neg + 1e-10)

        np.random.seed(42)
        for epoch in range(self.n_epochs):
            # Shuffle each epoch for better convergence
            idx = np.random.permutation(n_samples)
            X_sh, y_sh = X[idx], y_svm[idx]

            for i in range(n_samples):
                xi = X_sh[i]
                yi = y_sh[i]
                margin = yi * (np.dot(self.w, xi) + self.b)

                # Weight learning rate by class
                w_i = weight_pos if yi == 1 else weight_neg
                eff_lr = self.lr * w_i

                if margin >= 1:
                    # Correctly classified — only regularization gradient
                    dw = self.lambda_reg * self.w
                    db = 0
                else:
                    # Margin violated — hinge loss gradient
                    dw = self.lambda_reg * self.w - yi * xi
                    db = -yi

                # Update weights
                self.w -= eff_lr * dw
                self.b -= eff_lr * db

            if epoch % 200 == 0:
                loss = self._hinge_loss(X, y_svm)
                self.losses.append(loss)

        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        """Return raw decision scores."""
        return X @ self.w + self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict 0 (Non-Diabetic) or 1 (Diabetic) for a batch."""
        return (self.predict_raw(X) > 0).astype(int)

    def predict_single(self, x: np.ndarray) -> int:
        """Predict for a single (normalized) sample."""
        score = np.dot(self.w, x.flatten()) + self.b
        return 1 if score > 0 else 0

    def decision_score(self, x: np.ndarray) -> float:
        """Raw decision score (positive = more diabetic)."""
        return float(np.dot(self.w, x.flatten()) + self.b)
