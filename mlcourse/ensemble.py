"""Bagging and boosting (Lesson 10)."""

from __future__ import annotations

import numpy as np

from mlcourse.tree import DecisionTreeClassifier, DecisionTreeRegressor


class RandomForestClassifier:
    """Bagging of decision trees plus a random feature subset at every split.

    Each tree sees a bootstrap sample (drawn with replacement), so trees make
    different mistakes; averaging their votes lowers variance. Rows left out
    of a tree's sample give a free out-of-bag (OOB) accuracy estimate.
    """

    def __init__(self, n_estimators=50, max_depth=None, max_features="sqrt",
                 min_samples_leaf=1, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        n = len(y)
        self.classes_ = np.unique(y)
        self.estimators_ = []
        oob_votes = np.zeros((n, len(self.classes_)))
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, n)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                max_features=self.max_features,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(1 << 31)),
            )
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
            oob = np.setdiff1d(np.arange(n), idx)
            if len(oob):
                oob_votes[oob] += self._tree_proba(tree, X[oob])
        seen = oob_votes.sum(axis=1) > 0
        self.oob_score_ = float(np.mean(self.classes_[oob_votes[seen].argmax(1)] == y[seen]))
        return self

    def _tree_proba(self, tree, X):
        # a bootstrap sample may miss a class; align columns to self.classes_
        proba = tree.predict_proba(X)
        if proba.shape[1] == len(self.classes_):
            return proba
        out = np.zeros((len(X), len(self.classes_)))
        out[:, np.searchsorted(self.classes_, tree.classes_)] = proba
        return out

    def predict_proba(self, X):
        return np.mean([self._tree_proba(t, X) for t in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GradientBoostingRegressor:
    """Gradient boosting with squared loss.

    Start from the mean, then repeatedly fit a shallow tree to the residuals
    (the negative gradient of squared loss) and add it with a small step:
        F_m(x) = F_{m-1}(x) + learning_rate * tree_m(x)
    """

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 subsample=1.0, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        rng = np.random.default_rng(self.random_state)
        n = len(y)
        self.init_ = float(y.mean())
        pred = np.full(n, self.init_)
        self.estimators_ = []
        self.train_loss_ = []
        for _ in range(self.n_estimators):
            residual = y - pred
            idx = rng.choice(n, int(n * self.subsample), replace=False) if self.subsample < 1 else np.arange(n)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=int(rng.integers(1 << 31)))
            tree.fit(X[idx], residual[idx])
            pred += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
            self.train_loss_.append(float(np.mean((y - pred) ** 2)))
        return self

    def staged_predict(self, X):
        """Yield predictions after each boosting stage (for learning curves)."""
        pred = np.full(len(X), self.init_)
        for tree in self.estimators_:
            pred = pred + self.learning_rate * tree.predict(X)
            yield pred

    def predict(self, X):
        pred = np.full(len(X), self.init_)
        for tree in self.estimators_:
            pred += self.learning_rate * tree.predict(X)
        return pred
