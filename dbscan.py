"""
dbscan.py
---------
DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
implemented from scratch using NumPy only.

Purpose in this project:
    Detect OUTLIER / ABNORMAL patient records.
    Points labeled as noise (-1) are flagged as medical anomalies.

Key concepts:
    - epsilon (eps): neighborhood radius — how close two points must be to be "neighbors"
    - min_samples  : minimum points in a neighborhood to form a dense region
    - Core point   : has ≥ min_samples neighbors within eps
    - Border point : within eps of a core point but not core itself
    - Noise point  : not core, not reachable from any core → OUTLIER
"""

import numpy as np


class DBSCAN:
    NOISE = -1       # Label for outlier points
    UNVISITED = 0    # Internal marker for unprocessed points

    def __init__(self, eps=1.5, min_samples=5):
        """
        eps        : maximum distance between two points to be neighbors
        min_samples: minimum number of neighbors to be a core point
        """
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = None   # Final cluster labels for training data
        self.X_train = None   # Keep training data for inference

    def _euclidean_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute Euclidean distance between two points."""
        return np.sqrt(np.sum((a - b) ** 2))

    def _get_neighbors(self, X: np.ndarray, point_idx: int) -> list:
        """
        Find all points within eps distance from point at point_idx.
        Returns list of neighbor indices.
        """
        neighbors = []
        for i, point in enumerate(X):
            if self._euclidean_distance(X[point_idx], point) <= self.eps:
                neighbors.append(i)
        return neighbors

    def fit(self, X: np.ndarray):
        """
        Run DBSCAN on dataset X.
        Assigns self.labels_:
            -1 = noise/outlier
             0, 1, 2, ... = cluster IDs
        """
        self.X_train = X.copy()
        n_samples = len(X)
        labels = [self.UNVISITED] * n_samples
        cluster_id = 0

        for i in range(n_samples):
            if labels[i] != self.UNVISITED:
                continue  # Already processed

            # Get neighbors of point i
            neighbors = self._get_neighbors(X, i)

            if len(neighbors) < self.min_samples:
                # Not enough neighbors → mark as noise (for now)
                labels[i] = self.NOISE
            else:
                # This is a CORE point — start a new cluster
                cluster_id += 1
                labels[i] = cluster_id

                # Expand the cluster
                seed_set = list(neighbors)
                seed_set.remove(i)  # don't reprocess the core point itself

                j = 0
                while j < len(seed_set):
                    q = seed_set[j]

                    if labels[q] == self.NOISE:
                        # Border point — add to cluster
                        labels[q] = cluster_id

                    if labels[q] == self.UNVISITED:
                        labels[q] = cluster_id
                        # Check if q is also a core point
                        q_neighbors = self._get_neighbors(X, q)
                        if len(q_neighbors) >= self.min_samples:
                            # Expand further
                            for nb in q_neighbors:
                                if nb not in seed_set:
                                    seed_set.append(nb)

                    j += 1

        self.labels_ = np.array(labels)
        return self

    def is_outlier_single(self, x: np.ndarray) -> bool:
        """
        Check if a NEW single point is an outlier.
        Strategy: if the point has fewer than min_samples training neighbors
                  within eps, it's an outlier.
        """
        if self.X_train is None:
            raise ValueError("Call fit() before predicting.")

        x = x.flatten()
        neighbor_count = 0
        for train_point in self.X_train:
            if self._euclidean_distance(x, train_point) <= self.eps:
                neighbor_count += 1
                if neighbor_count >= self.min_samples:
                    return False  # Enough neighbors → NOT an outlier
        return True  # Too few neighbors → OUTLIER

    def outlier_count(self) -> int:
        """Return number of detected outliers in training data."""
        return int(np.sum(self.labels_ == self.NOISE))

    def outlier_ratio(self) -> float:
        """Return fraction of training samples that are outliers."""
        return self.outlier_count() / len(self.labels_)
