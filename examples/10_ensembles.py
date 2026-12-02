"""Lesson 10: one tree vs a random forest vs gradient boosting."""

import matplotlib.pyplot as plt
import numpy as np
from _common import header, save
from sklearn.datasets import load_breast_cancer, make_friedman1
from sklearn.ensemble import HistGradientBoostingClassifier

import mlcourse as mc

header("10 - Ensembles")
X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = mc.train_test_split(X, y, test_size=0.3, random_state=1, stratify=True)

tree = mc.DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
forest = mc.RandomForestClassifier(n_estimators=60, random_state=0).fit(Xtr, ytr)
hgb = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
print(f"single deep tree:          {mc.accuracy(yte, tree.predict(Xte)):.3f}")
print(f"random forest (ours, 60):  {mc.accuracy(yte, forest.predict(Xte)):.3f}   OOB estimate {forest.oob_score_:.3f}")
print(f"HistGradientBoosting (sk): {mc.accuracy(yte, hgb.predict(Xte)):.3f}")

# boosting: learning-rate / number-of-trees trade-off
Xr, yr = make_friedman1(800, noise=1.0, random_state=0)
Xtr, Xte, ytr, yte = mc.train_test_split(Xr, yr, test_size=0.3, random_state=0)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for lr in (1.0, 0.3, 0.05):
    gb = mc.GradientBoostingRegressor(n_estimators=200, learning_rate=lr, max_depth=3, random_state=0).fit(Xtr, ytr)
    test_curve = [mc.mse(yte, p) for p in gb.staged_predict(Xte)]
    ax.plot(test_curve, label=f"learning_rate={lr}")
    print(f"boosting lr={lr:<4}: best test MSE {min(test_curve):.2f} at {int(np.argmin(test_curve)) + 1} trees")
ax.set(xlabel="number of trees", ylabel="test MSE", yscale="log", title="Gradient boosting: smaller steps, more trees")
ax.legend()
save(fig, "10_boosting_lr")
