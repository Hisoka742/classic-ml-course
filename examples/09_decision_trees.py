"""Lesson 09: decision trees, depth as complexity, readable rules."""

import matplotlib.pyplot as plt
from _common import header, save
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.tree import DecisionTreeClassifier as SkTree
from sklearn.tree import export_text

import mlcourse as mc

header("09 - Decision trees")
iris = load_iris()
tree = SkTree(max_depth=2, random_state=0).fit(iris.data, iris.target)
print("Rules learned on iris (depth 2):\n")
print(export_text(tree, feature_names=list(iris.feature_names)))

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = mc.train_test_split(X, y, test_size=0.3, random_state=0, stratify=True)
depths = range(1, 13)
tr, te = [], []
for d in depths:
    m = mc.DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xtr, ytr)
    tr.append(mc.accuracy(ytr, m.predict(Xtr)))
    te.append(mc.accuracy(yte, m.predict(Xte)))
    print(f"depth {d:2d}: train {tr[-1]:.3f}  test {te[-1]:.3f}")
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(depths, tr, "o-", label="train")
ax.plot(depths, te, "o-", label="test")
ax.set(xlabel="max_depth", ylabel="accuracy", title="A deep tree memorises the training set")
ax.legend()
save(fig, "09_tree_depth")
