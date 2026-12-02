"""k-nearest neighbours (Lesson 07)."""

from __future__ import annotations

import numpy as np


class KNNClassifier:
    """Predict the majority class among the k closest training points.

    "Training" only stores the data; all the work happens at prediction time,
    which costs O(n_train) per query. Scale features first: distances are
    dominated by the feature with the largest range.
    """

    def __init__(self, k=5, weights="uniform"):
        if weights not in {"uniform", "distance"}:
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.k = k
        self.weights = weights

    def fit(self, X, y):
        self.X_ = np.asarray(X, float)
        self.y_ = np.asarray(y)
        self.classes_ = np.unique(self.y_)
        return self

    def _distances(self, X):
        X = np.asarray(X, float)
        # ||a - b||^2 = ||a||^2 - 2 a.b + ||b||^2, vectorised over all pairs
        sq = (X**2).sum(1)[:, None] - 2 * X @ self.X_.T + (self.X_**2).sum(1)[None, :]
        return np.sqrt(np.maximum(sq, 0.0))

    def predict_proba(self, X):
        dist = self._distances(X)
        nn = np.argsort(dist, axis=1)[:, : self.k]
        proba = np.zeros((len(dist), len(self.classes_)))
        for i, idx in enumerate(nn):
            w = np.ones(self.k) if self.weights == "uniform" else 1.0 / (dist[i, idx] + 1e-12)
            for j, cls in enumerate(self.classes_):
                proba[i, j] = w[self.y_[idx] == cls].sum()
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
