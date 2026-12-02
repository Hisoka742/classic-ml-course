"""Principal component analysis (Lesson 12)."""

from __future__ import annotations

import numpy as np


class PCA:
    """Project data onto the directions of maximal variance.

    Via SVD of the centred data X_c = U S V^T: the rows of V^T are the
    principal axes, and S^2 / (n - 1) are the variances along them.
    """

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        _, s, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        # deterministic sign: largest |loading| of each axis is positive
        signs = np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(1)])
        vt *= signs[:, None]
        var = s**2 / (len(X) - 1)
        self.components_ = vt[: self.n_components]
        self.explained_variance_ = var[: self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / var.sum()
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return np.asarray(Z, float) @ self.components_ + self.mean_
