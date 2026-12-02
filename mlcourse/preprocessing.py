"""Data splitting and feature scaling (Lesson 02)."""

from __future__ import annotations

import numpy as np


def train_test_split(X, y, test_size=0.2, random_state=None, stratify=False):
    """Shuffle and split arrays into train and test parts.

    With ``stratify=True`` each class keeps the same share in both parts.
    """
    X, y = np.asarray(X), np.asarray(y)
    rng = np.random.default_rng(random_state)
    if stratify:
        test_idx = []
        for cls in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == cls))
            test_idx.extend(idx[: int(round(len(idx) * test_size))])
        test_mask = np.zeros(len(y), dtype=bool)
        test_mask[test_idx] = True
    else:
        idx = rng.permutation(len(y))
        test_mask = np.zeros(len(y), dtype=bool)
        test_mask[idx[: int(round(len(y) * test_size))]] = True
    return X[~test_mask], X[test_mask], y[~test_mask], y[test_mask]


class StandardScaler:
    """Rescale every feature to zero mean and unit variance.

    Statistics are learned on the training set only, then reused on new data;
    fitting on the full dataset would leak test information (Lesson 06).
    """

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        return np.asarray(X, dtype=float) * self.scale_ + self.mean_
