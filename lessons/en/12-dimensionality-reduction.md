# 12. Dimensionality Reduction

[← 11. Clustering](11-clustering.md) · [Contents](../../README.md#syllabus) · Next: [13. Anomaly Detection →](13-anomaly-detection.md)

**After this lesson you can:** derive PCA from variance maximisation, implement it via SVD, decide how many components to keep, and use t-SNE / UMAP for visualisation responsibly.

---

## 1. Why reduce dimensions

- **Visualisation:** humans see 2-D and 3-D.
- **Compression and speed:** fewer features, faster models.
- **Noise reduction:** drop low-variance directions that are mostly noise.
- **Fighting the curse of dimensionality** for distance-based methods (Lesson 07).

## 2. Principal Component Analysis

Find orthogonal directions of **maximal variance**. The first principal component $v_1$ solves

$$v_1 = \arg\max_{\lVert v\rVert = 1} \operatorname{Var}(Xv) = \arg\max_{\lVert v\rVert = 1} v^\top \Sigma v$$

The solution is the top eigenvector of the covariance matrix $\Sigma$; its eigenvalue is the variance along it. Each next component maximises variance while staying orthogonal to the previous ones.

**Via SVD** (more stable): centre the data, $X_c = U S V^\top$. The rows of $V^\top$ are the principal axes, and the variances are $s_i^2 / (n - 1)$.

[`mlcourse/decomposition.py`](../../mlcourse/decomposition.py):

```python
self.mean_ = X.mean(axis=0)
_, s, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
self.components_ = vt[: self.n_components]
self.explained_variance_ratio_ = (s**2)[: self.n_components] / (s**2).sum()
```

Tested against scikit-learn; with all components, `inverse_transform` reconstructs the data exactly.

### How many components?

From [`examples/12_dimensionality_reduction.py`](../../examples/12_dimensionality_reduction.py), 8×8 digit images (64 features):

```
50% of variance kept with 5 of 64 components
80% of variance kept with 13 of 64 components
95% of variance kept with 29 of 64 components
```

Common rule: keep enough components for 90–99% of variance, or choose the number by downstream model performance.

### Caveats

- **Standardise** first if features have different units; otherwise the feature with the largest numbers dominates.
- PCA is **linear**: it cannot unfold curved structures.
- Components are mixtures of all features and can be hard to interpret.
- Fit PCA inside the pipeline, on training data only.

## 3. Non-linear methods for visualisation

![PCA vs t-SNE](../../assets/12_pca_tsne.png)

**t-SNE** keeps **neighbourhoods**: points close in the original space stay close in 2-D. The digits separate into clean islands, while PCA shows overlapping clouds.

Read t-SNE plots carefully:

- distances **between** clusters and cluster **sizes** mean little;
- `perplexity` (roughly, the number of neighbours, 5–50) changes the picture;
- different seeds give different layouts;
- no `transform` for new points; use it for visualisation, not as features.

**UMAP** is similar in spirit, faster, keeps more global structure and can transform new data (`umap-learn` package).

## 4. Other methods

| Method | Use |
|---|---|
| Truncated SVD (LSA) | sparse data such as TF-IDF text; no centring |
| Kernel PCA | non-linear PCA with a kernel (Lesson 08) |
| LDA (linear discriminant analysis) | supervised: directions that separate classes |
| Autoencoders | non-linear, neural-network based |

## 5. Exercises

1. Show that the variance of the projection $Xv$ (centred $X$) is $v^\top \Sigma v$.
2. Reconstruct a digit with 5, 13 and 29 components and display the images side by side.
3. Train logistic regression on digits with 10, 20 and 40 PCA components inside a pipeline. Plot accuracy against the number of components.
4. Run t-SNE with perplexity 5, 30 and 100. What changes?

## Further reading

- I. Jolliffe, *Principal Component Analysis*, 2002.
- L. van der Maaten, G. Hinton, *Visualizing Data using t-SNE*, 2008.
- M. Wattenberg et al., [*How to Use t-SNE Effectively*](https://distill.pub/2016/misread-tsne/), Distill, 2016.
