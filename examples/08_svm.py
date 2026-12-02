"""Lesson 08: margins, the C parameter and the kernel trick."""

import matplotlib.pyplot as plt
import numpy as np
from _common import header, save
from sklearn.datasets import make_blobs, make_circles
from sklearn.svm import SVC

import mlcourse as mc

header("08 - Support Vector Machines")
X, y = make_blobs(200, centers=2, cluster_std=1.5, random_state=6)
sc = mc.StandardScaler().fit(X)
Xs = sc.transform(X)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
xx, yy = np.meshgrid(np.linspace(Xs[:, 0].min() - .5, Xs[:, 0].max() + .5, 200),
                     np.linspace(Xs[:, 1].min() - .5, Xs[:, 1].max() + .5, 200))
G = np.c_[xx.ravel(), yy.ravel()]
for ax, C in zip(axes[:2], (1.0, 100.0)):
    svm = mc.LinearSVM(C=C, lr=0.5, n_iter=5000).fit(Xs, y)
    Z = svm.decision_function(G).reshape(xx.shape)
    ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"])
    ax.scatter(*Xs.T, c=y, cmap="coolwarm", s=15, edgecolor="k")
    ax.scatter(*Xs[svm.support_].T, s=80, facecolors="none", edgecolors="g", label="support vectors")
    acc = mc.accuracy(y, svm.predict(Xs))
    ax.set_title(f"C = {C}: {len(svm.support_)} support vectors, acc {acc:.2f}")
    print(f"C={C:<5} support vectors={len(svm.support_):3d}  margin width={2 / np.linalg.norm(svm.coef_):.2f}")
axes[0].legend(loc="lower left", fontsize=8)

Xc, yc = make_circles(300, factor=0.4, noise=0.08, random_state=0)
for kernel in ("linear", "rbf"):
    acc = SVC(kernel=kernel, C=1.0).fit(Xc, yc).score(Xc, yc)
    print(f"circles, {kernel:<6s} kernel accuracy: {acc:.2f}")
rbf = SVC(kernel="rbf", C=1.0, gamma=1.0).fit(Xc, yc)
xx, yy = np.meshgrid(np.linspace(-1.4, 1.4, 200), np.linspace(-1.4, 1.4, 200))
Z = rbf.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
axes[2].contourf(xx, yy, Z, levels=20, cmap="coolwarm", alpha=0.5)
axes[2].contour(xx, yy, Z, levels=[0], colors="k")
axes[2].scatter(*Xc.T, c=yc, cmap="coolwarm", s=12, edgecolor="k")
axes[2].set_title("RBF kernel separates circles")
save(fig, "08_svm_margin")
