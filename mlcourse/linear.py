"""Linear models trained with gradient descent or closed form (Lessons 03-05)."""

from __future__ import annotations

import numpy as np


class LinearRegressionGD:
    """Least-squares linear regression fitted by batch gradient descent.

    Loss: L(w, b) = 1/n * sum((X w + b - y)^2) + alpha * ||w||^2
    Gradient: dL/dw = 2/n * X^T (X w + b - y) + 2 * alpha * w
              dL/db = 2/n * sum(X w + b - y)

    Features should be standardised, otherwise one learning rate cannot suit
    all directions and descent zig-zags.
    """

    def __init__(self, lr=0.05, n_iter=2000, alpha=0.0, tol=1e-10):
        self.lr = lr
        self.n_iter = n_iter
        self.alpha = alpha
        self.tol = tol

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, d = X.shape
        self.coef_ = np.zeros(d)
        self.intercept_ = 0.0
        self.loss_history_ = []
        for _ in range(self.n_iter):
            residual = X @ self.coef_ + self.intercept_ - y
            loss = np.mean(residual**2) + self.alpha * self.coef_ @ self.coef_
            self.loss_history_.append(loss)
            grad_w = 2 / n * X.T @ residual + 2 * self.alpha * self.coef_
            grad_b = 2 / n * residual.sum()
            self.coef_ -= self.lr * grad_w
            self.intercept_ -= self.lr * grad_b
            if len(self.loss_history_) > 1 and abs(self.loss_history_[-2] - loss) < self.tol:
                break
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


class RidgeRegression:
    """L2-regularised linear regression, closed form.

    w = (X^T X + alpha * I)^-1 X^T y  on centred data; the intercept is not
    penalised. With alpha = 0 this is ordinary least squares.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        d = X.shape[1]
        self.coef_ = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(d), Xc.T @ yc)
        self.intercept_ = y_mean - x_mean @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


def sigmoid(z):
    """Numerically stable logistic function."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class LogisticRegressionGD:
    """Binary logistic regression with log-loss and optional L2 penalty.

    p(y=1 | x) = sigmoid(x w + b)
    Loss: -1/n * sum(y log p + (1 - y) log(1 - p)) + alpha * ||w||^2
    Gradient: dL/dw = 1/n * X^T (p - y) + 2 * alpha * w
    """

    def __init__(self, lr=0.1, n_iter=3000, alpha=0.0):
        self.lr = lr
        self.n_iter = n_iter
        self.alpha = alpha

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, d = X.shape
        self.coef_ = np.zeros(d)
        self.intercept_ = 0.0
        self.loss_history_ = []
        eps = 1e-12
        for _ in range(self.n_iter):
            p = sigmoid(X @ self.coef_ + self.intercept_)
            loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            self.loss_history_.append(loss + self.alpha * self.coef_ @ self.coef_)
            self.coef_ -= self.lr * (X.T @ (p - y) / n + 2 * self.alpha * self.coef_)
            self.intercept_ -= self.lr * np.mean(p - y)
        return self

    def predict_proba(self, X):
        p = sigmoid(np.asarray(X, float) @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
