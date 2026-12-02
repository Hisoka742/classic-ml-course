"""Lesson 05: logistic regression, probabilities and the decision threshold."""

import matplotlib.pyplot as plt
import numpy as np
from _common import header, save
from sklearn.datasets import load_breast_cancer, make_moons

import mlcourse as mc

header("05 - Logistic regression")
X, y = load_breast_cancer(return_X_y=True)
y = 1 - y  # make "malignant" the positive class (1)
Xtr, Xte, ytr, yte = mc.train_test_split(X, y, test_size=0.25, random_state=0, stratify=True)
sc = mc.StandardScaler().fit(Xtr)
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

clf = mc.LogisticRegressionGD(lr=0.1, n_iter=3000, alpha=0.01).fit(Xtr, ytr)
proba = clf.predict_proba(Xte)[:, 1]
print(f"ROC AUC: {mc.roc_auc(yte, proba):.4f}")
print("threshold  precision  recall   (positive = malignant)")
for t in (0.1, 0.3, 0.5, 0.7, 0.9):
    pred = (proba >= t).astype(int)
    print(f"   {t:.1f}       {mc.precision(yte, pred):.3f}    {mc.recall(yte, pred):.3f}")
print("In screening, a missed cancer costs more than a false alarm -> pick a low threshold.")

# decision boundary on a 2-D toy problem: linear model vs non-linear data
Xm, ym = make_moons(300, noise=0.25, random_state=0)
lin = mc.LogisticRegressionGD().fit(Xm, ym)
Xpoly = np.column_stack([Xm, Xm**2, Xm[:, :1] * Xm[:, 1:], Xm**3])
sc2 = mc.StandardScaler().fit(Xpoly)
poly = mc.LogisticRegressionGD(n_iter=5000).fit(sc2.transform(Xpoly), ym)

xx, yy = np.meshgrid(np.linspace(-1.5, 2.5, 300), np.linspace(-1, 1.5, 300))
G = np.c_[xx.ravel(), yy.ravel()]
Gpoly = sc2.transform(np.column_stack([G, G**2, G[:, :1] * G[:, 1:], G**3]))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, model, grid, title in [(axes[0], lin, G, "raw features: straight line"),
                               (axes[1], poly, Gpoly, "polynomial features: curved boundary")]:
    ax.contourf(xx, yy, model.predict_proba(grid)[:, 1].reshape(xx.shape), levels=20, cmap="RdBu_r", alpha=0.6)
    ax.scatter(*Xm.T, c=ym, cmap="RdBu_r", edgecolor="k", s=15)
    ax.set_title(title)
save(fig, "05_logistic_boundary")
