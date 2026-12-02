"""Lesson 04: overfitting, bias-variance and regularisation on a polynomial."""

import matplotlib.pyplot as plt
import numpy as np
from _common import header, save
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import mlcourse as mc

header("04 - Regularisation and the bias-variance trade-off")
rng = np.random.default_rng(1)


def f(x):
    return np.sin(2 * np.pi * x)


x_train = rng.uniform(0, 1, 20)
y_train = f(x_train) + rng.normal(0, 0.25, 20)
x_test = rng.uniform(0, 1, 500)
y_test = f(x_test) + rng.normal(0, 0.25, 500)

# 1. model complexity: train vs test error
degrees = range(1, 16)
train_err, test_err = [], []
for d in degrees:
    m = make_pipeline(PolynomialFeatures(d), StandardScaler(), Ridge(alpha=1e-8)).fit(x_train[:, None], y_train)
    train_err.append(mc.mse(y_train, m.predict(x_train[:, None])))
    test_err.append(mc.mse(y_test, m.predict(x_test[:, None])))
best = list(degrees)[int(np.argmin(test_err))]
print(f"best degree by test error: {best}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(degrees, train_err, "o-", label="train")
axes[0].plot(degrees, test_err, "o-", label="test")
axes[0].set(xlabel="polynomial degree", ylabel="MSE", yscale="log", title="Underfit  ->  good  ->  overfit")
axes[0].legend()

# 2. same degree-15 model, different penalties
grid = np.linspace(0, 1, 300)[:, None]
axes[1].scatter(x_train, y_train, s=18, c="k", zorder=3, label="train data")
axes[1].plot(grid, f(grid), "k--", lw=1, label="true function")
for alpha in (1e-8, 1e-3, 1.0):
    m = make_pipeline(PolynomialFeatures(15), StandardScaler(), Ridge(alpha=alpha)).fit(x_train[:, None], y_train)
    axes[1].plot(grid, m.predict(grid), label=f"ridge alpha={alpha:g}")
    print(f"ridge alpha={alpha:<6g} test MSE {mc.mse(y_test, m.predict(x_test[:, None])):.3f}")
axes[1].set(ylim=(-2, 2), title="Degree 15: L2 penalty tames the wiggles")
axes[1].legend(fontsize=8)
save(fig, "04_bias_variance")

# 3. L1 produces exact zeros (feature selection), L2 does not
lasso = make_pipeline(PolynomialFeatures(15), StandardScaler(), Lasso(alpha=0.01, max_iter=50000))
lasso.fit(x_train[:, None], y_train)
print(f"lasso: {np.sum(lasso[-1].coef_ == 0)} of {lasso[-1].coef_.size} weights are exactly zero")
