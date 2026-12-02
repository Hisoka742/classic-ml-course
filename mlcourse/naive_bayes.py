"""Gaussian Naive Bayes (Lesson 07)."""

from __future__ import annotations

import numpy as np


class GaussianNaiveBayes:
    """Bayes' rule with the "naive" assumption that features are independent
    given the class, each following a normal distribution.

    log p(c | x) = log p(c) + sum_j log N(x_j; mu_cj, sigma_cj^2) + const
    """

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)
        eps = self.var_smoothing * X.var(axis=0).max()
        self.theta_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        self.var_ = np.array([X[y == c].var(axis=0) + eps for c in self.classes_])
        self.class_prior_ = np.array([np.mean(y == c) for c in self.classes_])
        return self

    def _joint_log_likelihood(self, X):
        X = np.asarray(X, float)
        out = []
        for prior, mu, var in zip(self.class_prior_, self.theta_, self.var_):
            log_lik = -0.5 * np.sum(np.log(2 * np.pi * var) + (X - mu) ** 2 / var, axis=1)
            out.append(np.log(prior) + log_lik)
        return np.column_stack(out)

    def predict_proba(self, X):
        jll = self._joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)  # avoid overflow in exp
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]
