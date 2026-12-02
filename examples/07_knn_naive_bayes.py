"""Lesson 07: k-NN (choosing k, why scaling matters) and Gaussian Naive Bayes."""

import matplotlib.pyplot as plt
import numpy as np
from _common import header, save
from sklearn.datasets import load_wine

import mlcourse as mc

header("07 - k-NN and Naive Bayes")
X, y = load_wine(return_X_y=True)
Xtr, Xte, ytr, yte = mc.train_test_split(X, y, test_size=0.3, random_state=0, stratify=True)

raw = mc.KNNClassifier(k=5).fit(Xtr, ytr)
sc = mc.StandardScaler().fit(Xtr)
scaled = mc.KNNClassifier(k=5).fit(sc.transform(Xtr), ytr)
print(f"k-NN without scaling: {mc.accuracy(yte, raw.predict(Xte)):.3f}")
print(f"k-NN with scaling:    {mc.accuracy(yte, scaled.predict(sc.transform(Xte))):.3f}")
print(f"(feature ranges: proline up to {X[:, 12].max():.0f}, hue up to {X[:, 10].max():.1f})")

ks = range(1, 40, 2)
tr_acc, te_acc = [], []
for k in ks:
    m = mc.KNNClassifier(k=k).fit(sc.transform(Xtr), ytr)
    tr_acc.append(mc.accuracy(ytr, m.predict(sc.transform(Xtr))))
    te_acc.append(mc.accuracy(yte, m.predict(sc.transform(Xte))))
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(ks, tr_acc, "o-", label="train")
ax.plot(ks, te_acc, "o-", label="test")
ax.set(xlabel="k", ylabel="accuracy", title="Small k overfits, large k underfits")
ax.legend()
save(fig, "07_knn_k")

nb = mc.GaussianNaiveBayes().fit(Xtr, ytr)
print(f"Gaussian Naive Bayes: {mc.accuracy(yte, nb.predict(Xte)):.3f}  (no scaling needed, trains in one pass)")
print("class means of 'alcohol':", np.round(nb.theta_[:, 0], 2))
