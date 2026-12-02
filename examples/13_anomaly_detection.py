"""Lesson 13: anomaly detection with a Gaussian model, Isolation Forest and LOF."""

import numpy as np
from _common import header
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

import mlcourse as mc

header("13 - Anomaly detection (synthetic card transactions)")
rng = np.random.default_rng(0)
normal = np.column_stack([rng.lognormal(3.5, 0.6, 2000), rng.normal(14, 3, 2000)])  # amount, hour
fraud = np.column_stack([rng.lognormal(4.8, 0.7, 25), rng.normal(5, 4, 25)])       # larger, often at night
X = np.vstack([normal, fraud])
y = np.r_[np.zeros(len(normal)), np.ones(len(fraud))].astype(int)
X_feat = np.column_stack([np.log(X[:, 0]), X[:, 1]])  # log makes the amount roughly Gaussian

# 1. Gaussian density fitted on normal-only data; low density = anomaly
mu, sd = X_feat[y == 0].mean(0), X_feat[y == 0].std(0)
log_density = -0.5 * (((X_feat - mu) / sd) ** 2).sum(1)
scores = {"Gaussian density": -log_density}

# 2. unsupervised detectors on everything
scores["Isolation Forest"] = -IsolationForest(random_state=0).fit(X_feat).score_samples(X_feat)
lof = LocalOutlierFactor(n_neighbors=30).fit(X_feat)
scores["Local Outlier Factor"] = -lof.negative_outlier_factor_

print(f"fraud share: {y.mean():.2%}\n")
for name, s in scores.items():
    top = np.argsort(-s)[: y.sum()]  # flag as many points as there are frauds
    print(f"{name:<22s} ROC AUC {mc.roc_auc(y, s):.3f}   frauds caught in top-{y.sum()}: {y[top].sum()}/{y.sum()}")
