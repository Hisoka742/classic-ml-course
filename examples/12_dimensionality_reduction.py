"""Lesson 12: PCA (explained variance, compression) and t-SNE for visualisation."""

import matplotlib.pyplot as plt
import numpy as np
from _common import header, save
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE

import mlcourse as mc

header("12 - Dimensionality reduction")
X, y = load_digits(return_X_y=True)  # 8x8 images -> 64 features
pca_full = mc.PCA(64).fit(X)
cum = np.cumsum(pca_full.explained_variance_ratio_)
for share in (0.5, 0.8, 0.95):
    print(f"{share:.0%} of variance kept with {int(np.searchsorted(cum, share)) + 1} of 64 components")

pca2 = mc.PCA(2).fit_transform(X)
emb = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].plot(np.arange(1, 65), cum, ".-")
axes[0].axhline(0.95, ls="--", c="k", lw=1)
axes[0].set(xlabel="components", ylabel="cumulative explained variance", title="PCA on digits")
panels = [(axes[1], pca2, "PCA: linear, global structure"), (axes[2], emb, "t-SNE: non-linear, local clusters")]
for ax, Z, title in panels:
    sc = ax.scatter(*Z.T, c=y, cmap="tab10", s=6)
    ax.set_title(title)
fig.colorbar(sc, ax=axes[2], ticks=range(10))
save(fig, "12_pca_tsne")
