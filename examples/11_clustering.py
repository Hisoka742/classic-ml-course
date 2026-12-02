"""Lesson 11: k-means, choosing k, and when density-based clustering wins."""

import matplotlib.pyplot as plt
from _common import header, save
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import silhouette_score

import mlcourse as mc

header("11 - Clustering")
X, _ = make_blobs(500, centers=4, cluster_std=1.0, random_state=7)
print(" k   inertia   silhouette")
ks, inertias = range(2, 9), []
for k in ks:
    km = mc.KMeans(k, random_state=0).fit(X)
    inertias.append(km.inertia_)
    print(f"{k:2d} {km.inertia_:9.1f}   {silhouette_score(X, km.labels_):.3f}")

Xm, _ = make_moons(400, noise=0.06, random_state=0)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
axes[0].plot(ks, inertias, "o-")
axes[0].set(xlabel="k", ylabel="inertia", title="Elbow method: bend at k = 4")
axes[1].scatter(*Xm.T, c=mc.KMeans(2, random_state=0).fit_predict(Xm), cmap="viridis", s=10)
axes[1].set_title("k-means on moons: wrong (assumes round clusters)")
axes[2].scatter(*Xm.T, c=DBSCAN(eps=0.2, min_samples=5).fit_predict(Xm), cmap="viridis", s=10)
axes[2].set_title("DBSCAN: follows the density")
save(fig, "11_clustering")
