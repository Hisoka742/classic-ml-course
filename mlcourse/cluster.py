"""k-means clustering (Lesson 11)."""

from __future__ import annotations

import numpy as np


class KMeans:
    """Lloyd's algorithm with k-means++ initialisation.

    Repeat until assignments stop changing:
      1. assign each point to the nearest centroid;
      2. move each centroid to the mean of its points.
    Each step can only lower the inertia (sum of squared distances), so the
    algorithm converges, but to a local optimum: hence several restarts.
    """

    def __init__(self, n_clusters=3, n_init=10, max_iter=300, tol=1e-6, random_state=None):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _init_pp(self, X, rng):
        centers = [X[rng.integers(len(X))]]
        for _ in range(1, self.n_clusters):
            d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        return np.array(centers)

    @staticmethod
    def _sq_dist(X, centers):
        return ((X[:, None, :] - centers[None]) ** 2).sum(-1)

    def _single_run(self, X, rng):
        centers = self._init_pp(X, rng)
        n_iter = 0
        for _ in range(self.max_iter):
            n_iter += 1
            labels = self._sq_dist(X, centers).argmin(1)
            new = np.array([
                X[labels == k].mean(0) if np.any(labels == k) else centers[k]
                for k in range(self.n_clusters)
            ])
            shift = np.sum((new - centers) ** 2)
            centers = new
            if shift < self.tol:
                break
        d2 = self._sq_dist(X, centers)
        return centers, d2.argmin(1), float(d2.min(1).sum()), n_iter

    def fit(self, X):
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            run = self._single_run(X, rng)
            if best is None or run[2] < best[2]:
                best = run
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X):
        return self._sq_dist(np.asarray(X, float), self.cluster_centers_).argmin(1)

    def fit_predict(self, X):
        return self.fit(X).labels_
