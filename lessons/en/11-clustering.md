# 11. Clustering

[← 10. Ensembles](10-ensembles.md) · [Contents](../../README.md#syllabus) · Next: [12. Dimensionality Reduction →](12-dimensionality-reduction.md)

**After this lesson you can:** implement k-means, choose the number of clusters, and pick a method that matches the shape of your clusters.

---

## 1. The task

Group similar objects without labels: customer segments, topics of documents, colour quantisation. There is no single "correct" answer, so the method and the similarity measure encode your assumptions.

## 2. k-means

Find $k$ centroids $\mu_1, \dots, \mu_k$ that minimise the **inertia** (within-cluster sum of squares):

$$J = \sum_{i=1}^{n} \min_{j} \lVert x_i - \mu_j \rVert^2$$

**Lloyd's algorithm** alternates two steps, each of which can only lower $J$:

1. **assign** every point to its nearest centroid;
2. **update** every centroid to the mean of its points.

It always converges, but to a **local** minimum, so run it several times (`n_init`) and keep the best. **k-means++** initialisation spreads the starting centroids out: each next centroid is drawn with probability proportional to its squared distance from the existing ones.

[`mlcourse/cluster.py`](../../mlcourse/cluster.py) implements both. Its inertia matches scikit-learn to 0.1%, and it recovers four blobs with adjusted Rand index > 0.95.

### Assumptions

k-means assumes clusters are roughly **spherical, similar in size and density**. It is sensitive to scale (standardise first) and to outliers.

## 3. Choosing $k$

From [`examples/11_clustering.py`](../../examples/11_clustering.py), four true blobs:

```
 k   inertia   silhouette
 3    4313.3   0.763
 4     919.9   0.811   <- elbow and best silhouette
 5     817.9   0.693
```

- **Elbow method:** inertia always falls with $k$; look for the bend.
- **Silhouette score:** $s = \dfrac{b - a}{\max(a, b)}$, where $a$ is the mean distance to the own cluster and $b$ to the nearest other cluster. Ranges from −1 to 1; higher is better.
- **Domain sense:** five customer segments the marketing team can act on beat eight "optimal" ones nobody uses.

## 4. Beyond k-means

![Clustering](../../assets/11_clustering.png)

| Method | Idea | Strengths | Weaknesses |
|---|---|---|---|
| **DBSCAN** | dense regions are clusters; sparse points are noise | any shape, finds outliers, no $k$ | needs `eps` and `min_samples`; struggles with varying density |
| **Hierarchical (agglomerative)** | repeatedly merge the closest clusters; cut the dendrogram | no $k$ in advance, visual dendrogram | $O(n^2)$ memory |
| **Gaussian mixture (GMM)** | data is a mix of Gaussians; fitted by EM | soft assignments, elliptical clusters | assumes Gaussian shape, needs $k$ |
| **HDBSCAN** | DBSCAN over many densities | varying density, few parameters | slower |

On two interleaved moons, k-means cuts straight across them; DBSCAN follows the density and gets them right.

**Linkage** in hierarchical clustering: *single* (closest pair, makes chains), *complete* (farthest pair, compact clusters), *average*, and *Ward* (minimal increase in variance, similar to k-means).

## 5. Evaluating clusters

- **Internal** (no labels): silhouette, Davies–Bouldin, inertia.
- **External** (labels exist, e.g. for checking a method): adjusted Rand index, normalised mutual information.
- **Practical:** are the clusters stable across random seeds and subsamples? Can you describe each one in plain words?

## 6. Exercises

1. Prove that the update step (mean of points) minimises the sum of squared distances to a single centre.
2. Run `mlcourse.KMeans` with `n_init=1` for 20 seeds on the blobs. How often does it get stuck in a worse local minimum?
3. Tune `eps` for DBSCAN on the moons using the k-distance plot.
4. Cluster the digits dataset with k-means ($k = 10$) and compare clusters with true labels via ARI.

## Further reading

- *The Elements of Statistical Learning*, ch. 14.3.
- M. Ester et al., *A Density-Based Algorithm for Discovering Clusters (DBSCAN)*, 1996.
- D. Arthur, S. Vassilvitskii, *k-means++: The Advantages of Careful Seeding*, 2007.
