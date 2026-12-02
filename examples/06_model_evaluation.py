"""Lesson 06: cross-validation, metric choice and data leakage."""

import matplotlib.pyplot as plt
import numpy as np
from _common import header, save
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

header("06 - Model evaluation")

# 1. imbalanced data: accuracy lies
X, y = make_classification(n_samples=4000, weights=[0.97], n_informative=4, random_state=0)
print(f"positives: {y.mean():.1%}  -> 'always negative' already scores {1 - y.mean():.1%} accuracy")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xtr, ytr)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
RocCurveDisplay.from_estimator(clf, Xte, yte, ax=axes[0])
axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_title("ROC curve")
PrecisionRecallDisplay.from_estimator(clf, Xte, yte, ax=axes[1])
axes[1].axhline(yte.mean(), ls="--", c="k", lw=1, label="random")
axes[1].set_title("Precision-recall: honest for rare positives")
save(fig, "06_roc_pr")

# 2. the classic leakage bug: feature selection before cross-validation
rng = np.random.default_rng(0)
X_noise = rng.normal(size=(100, 10000))  # pure noise, no signal at all
y_noise = rng.integers(0, 2, 100)
cv = StratifiedKFold(5, shuffle=True, random_state=0)

X_selected = SelectKBest(f_classif, k=20).fit_transform(X_noise, y_noise)  # sees ALL labels -> leak
leaky = cross_val_score(LogisticRegression(), X_selected, y_noise, cv=cv).mean()
honest = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression()),
                         X_noise, y_noise, cv=cv).mean()
print("\npure-noise data, true accuracy = 50%")
print(f"  selection outside CV (leak): {leaky:.0%}   <- looks like a great model")
print(f"  selection inside pipeline:   {honest:.0%}   <- the truth")
