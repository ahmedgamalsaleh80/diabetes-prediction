"""
kmeans.py
---------
K-Means clustering implemented from scratch using NumPy only.

Purpose in this project:
    Cluster patients into 3 risk groups:
        - Low Risk
        - Medium Risk
        - High Risk

Algorithm steps:
    1. Initialize K centroids randomly from data points
    2. Assign each point to the nearest centroid (Euclidean distance)
    3. Update centroids to be the mean of assigned points
    4. Repeat until centroids stop changing (convergence)
"""

import numpy as np


RISK_LABELS = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}


class KMeans:
    def __init__(self, k=3, max_iters=100, seed=42):
        """
        k        : number of clusters (3 for Low/Medium/High risk)
        max_iters: maximum iterations before stopping
        seed     : for reproducibility
        """
        self.k = k
        self.max_iters = max_iters
        self.seed = seed
        self.centroids = None       # shape (k, n_features)
        self.risk_map = {}          # maps cluster_id → risk label

    def _euclidean_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute Euclidean distance between two vectors."""
        return np.sqrt(np.sum((a - b) ** 2))

    def _assign_clusters(self, X: np.ndarray) -> np.ndarray:
        """
        For each sample, find the nearest centroid.
        Returns array of cluster assignments (shape: n_samples,)
        """
        labels = []
        for x in X:
            distances = [self._euclidean_distance(x, c) for c in self.centroids]
            labels.append(np.argmin(distances))
        return np.array(labels)

    def _update_centroids(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        Recompute centroids as the mean of all points in each cluster.
        """
        new_centroids = np.zeros((self.k, X.shape[1]))
        for k in range(self.k):
            points_in_cluster = X[labels == k]
            if len(points_in_cluster) > 0:
                new_centroids[k] = points_in_cluster.mean(axis=0)
            else:
                # If a cluster is empty, keep the old centroid
                new_centroids[k] = self.centroids[k]
        return new_centroids

    def fit(self, X: np.ndarray):
        """
        Train K-Means on data X.
        """
        np.random.seed(self.seed)

        # Step 1: Initialize centroids by randomly picking K data points
        init_indices = np.random.choice(len(X), self.k, replace=False)
        self.centroids = X[init_indices].copy()

        for iteration in range(self.max_iters):
            # Step 2: Assign each point to nearest centroid
            labels = self._assign_clusters(X)

            # Step 3: Update centroids
            new_centroids = self._update_centroids(X, labels)

            # Step 4: Check convergence (centroids didn't change)
            if np.allclose(self.centroids, new_centroids):
                break

            self.centroids = new_centroids

        # After fitting, map cluster IDs to risk levels
        # Risk is determined by the average "danger" of each centroid
        # We use the mean of all features as a proxy for risk
        centroid_risk_scores = self.centroids.mean(axis=1)
        rank = np.argsort(centroid_risk_scores)  # ascending
        self.risk_map = {
            rank[0]: "Low Risk",
            rank[1]: "Medium Risk",
            rank[2]: "High Risk"
        }
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign cluster labels to new data."""
        return self._assign_clusters(X)

    def predict_risk(self, X: np.ndarray) -> list:
        """Return risk level strings for new data."""
        labels = self.predict(X)
        return [self.risk_map[label] for label in labels]

    def predict_single(self, x: np.ndarray) -> str:
        """Predict risk level for a single (normalized) sample."""
        distances = [self._euclidean_distance(x.flatten(), c) for c in self.centroids]
        cluster_id = np.argmin(distances)
        return self.risk_map[cluster_id]
