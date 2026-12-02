"""Linear soft-margin SVM (Lesson 08)."""

from __future__ import annotations

import numpy as np


class LinearSVM:
    """Soft-margin linear SVM trained by sub-gradient descent on the primal.

    Labels are {0, 1} externally and mapped to {-1, +1} internally.
    Objective: 1/2 ||w||^2 + C * mean(max(0, 1 - y (x w + b)))
    Points with margin y (x w + b) < 1 are inside the margin or misclassified;
    only they push on the decision boundary. These are the support vectors.
    """

    def __init__(self, C=1.0, lr=0.01, n_iter=2000, random_state=0):
        self.C = C
        self.lr = lr
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, float)
        y_signed = np.where(np.asarray(y) == 1, 1.0, -1.0)
        n, d = X.shape
        self.coef_ = np.zeros(d)
        self.intercept_ = 0.0
        for t in range(1, self.n_iter + 1):
            margin = y_signed * (X @ self.coef_ + self.intercept_)
            active = margin < 1
            grad_w = self.coef_ - self.C * (y_signed[active, None] * X[active]).sum(0) / n
            grad_b = -self.C * y_signed[active].sum() / n
            step = self.lr / np.sqrt(t)  # decaying step for sub-gradient descent
            self.coef_ -= step * grad_w
            self.intercept_ -= step * grad_b
        margin = y_signed * (X @ self.coef_ + self.intercept_)
        self.support_ = np.flatnonzero(margin <= 1 + 1e-6)
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
