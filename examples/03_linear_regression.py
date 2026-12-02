"""Lesson 03: linear regression three ways: closed form, our GD, scikit-learn."""

import matplotlib.pyplot as plt
import numpy as np
from _common import header, save
from sklearn.datasets import fetch_california_housing, load_diabetes
from sklearn.linear_model import LinearRegression

import mlcourse as mc

header("03 - Linear regression")
try:
    X, y = fetch_california_housing(return_X_y=True)
    name = "California housing"
except Exception:  # no internet: fall back to a bundled dataset
    X, y = load_diabetes(return_X_y=True)
    name = "Diabetes"
Xtr, Xte, ytr, yte = mc.train_test_split(X, y, test_size=0.2, random_state=0)
scaler = mc.StandardScaler().fit(Xtr)
Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
print(f"dataset: {name}, train {Xtr.shape}, test {Xte.shape}")

ols = mc.RidgeRegression(alpha=0.0).fit(Xtr, ytr)  # alpha=0 -> normal equation
fig, ax = plt.subplots(figsize=(6, 3.5))
for lr in (0.01, 0.1, 0.5):
    gd = mc.LinearRegressionGD(lr=lr, n_iter=500, tol=0).fit(Xtr, ytr)
    ax.plot(gd.loss_history_, label=f"lr = {lr}")
ax.set(xlabel="iteration", ylabel="training MSE", title="Gradient descent: effect of learning rate", yscale="log")
ax.legend()
save(fig, "03_gd_learning_rate")

gd = mc.LinearRegressionGD(lr=0.1, n_iter=10000).fit(Xtr, ytr)
sk = LinearRegression().fit(Xtr, ytr)
for label, m in [("normal equation", ols), ("gradient descent", gd), ("scikit-learn", sk)]:
    p = m.predict(Xte)
    print(f"{label:<17s} test MSE {mc.mse(yte, p):9.4f}   R^2 {mc.r2_score(yte, p):.4f}")
print("max |w_gd - w_ols| =", float(np.max(np.abs(gd.coef_ - ols.coef_))))
