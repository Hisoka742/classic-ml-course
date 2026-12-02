"""CART decision trees (Lesson 09)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class _Node:
    value: np.ndarray | float  # class distribution (classifier) or mean (regressor)
    feature: int | None = None
    threshold: float | None = None
    left: _Node | None = None
    right: _Node | None = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class _BaseTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    # subclasses define _impurity(y) and _leaf_value(y)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self._rng = np.random.default_rng(self.random_state)
        self.n_features_in_ = X.shape[1]
        self._prepare(y)
        self.root_ = self._grow(X, y, depth=0)
        return self

    def _prepare(self, y):
        pass

    def _n_candidate_features(self):
        d = self.n_features_in_
        if self.max_features is None:
            return d
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(d)))
        return max(1, min(d, int(self.max_features)))

    def _best_split(self, X, y):
        n = len(y)
        parent = self._impurity(y)
        best = (None, None, 0.0)  # feature, threshold, gain
        features = self._rng.choice(self.n_features_in_, self._n_candidate_features(), replace=False)
        for j in features:
            order = np.argsort(X[:, j])
            xs, ys = X[order, j], y[order]
            for i in range(self.min_samples_leaf, n - self.min_samples_leaf + 1):
                if xs[i] == xs[i - 1]:
                    continue  # cannot split between equal values
                left, right = ys[:i], ys[i:]
                child = (len(left) * self._impurity(left) + len(right) * self._impurity(right)) / n
                gain = parent - child
                if gain > best[2]:
                    best = (j, (xs[i] + xs[i - 1]) / 2, gain)
        return best

    def _grow(self, X, y, depth):
        node = _Node(value=self._leaf_value(y))
        if (self.max_depth is not None and depth >= self.max_depth) or len(y) < self.min_samples_split \
                or self._impurity(y) == 0:
            return node
        feature, threshold, gain = self._best_split(X, y)
        if feature is None or gain <= 0:
            return node
        mask = X[:, feature] <= threshold
        node.feature, node.threshold = feature, threshold
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    def _predict_one(self, x):
        node = self.root_
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def get_depth(self):
        def depth(node):
            return 0 if node.is_leaf else 1 + max(depth(node.left), depth(node.right))
        return depth(self.root_)


class DecisionTreeClassifier(_BaseTree):
    """Classification tree with Gini impurity: G = 1 - sum_k p_k^2."""

    def _prepare(self, y):
        self.classes_ = np.unique(y)

    def _impurity(self, y):
        _, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        return 1.0 - np.sum(p**2)

    def _leaf_value(self, y):
        return np.array([np.mean(y == c) for c in self.classes_])

    def predict_proba(self, X):
        return np.array([self._predict_one(x) for x in np.asarray(X, float)])

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class DecisionTreeRegressor(_BaseTree):
    """Regression tree: impurity is the variance, a leaf predicts the mean."""

    def _impurity(self, y):
        return float(np.var(y)) if len(y) else 0.0

    def _leaf_value(self, y):
        return float(np.mean(y))

    def predict(self, X):
        return np.array([self._predict_one(x) for x in np.asarray(X, float)])
