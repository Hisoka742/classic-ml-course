# 07. k-Nearest Neighbours and Naive Bayes

[← 06. Model Evaluation](06-model-evaluation.md) · [Contents](../../README.md#syllabus) · Next: [08. Support Vector Machines →](08-svm.md)

**After this lesson you can:** explain and implement two very different simple classifiers: one that stores the data, one that models it probabilistically.

---

## Part A. k-Nearest Neighbours

### 1. Idea

To classify a point, find the $k$ closest training points and take a majority vote (or the mean, for regression). No training at all: the model **is** the data.

### 2. Choices

- **$k$:** small $k$ gives a jagged boundary (high variance); large $k$ gives a smooth one (high bias).
- **Distance:** Euclidean by default; Manhattan, cosine for text.
- **Weights:** `uniform` or `distance` (closer neighbours count more).

![Choosing k](../../assets/07_knn_k.png)

### 3. Scaling is mandatory

Distances are dominated by the feature with the largest range. From [`examples/07_knn_naive_bayes.py`](../../examples/07_knn_naive_bayes.py) on the wine dataset:

```
k-NN without scaling: 0.642
k-NN with scaling:    0.962
(feature ranges: proline up to 1680, hue up to 1.7)
```

### 4. From scratch

[`mlcourse/neighbors.py`](../../mlcourse/neighbors.py) computes all pairwise distances at once with $\lVert a - b\rVert^2 = \lVert a\rVert^2 - 2a^\top b + \lVert b\rVert^2$:

```python
sq = (X**2).sum(1)[:, None] - 2 * X @ self.X_.T + (self.X_**2).sum(1)[None, :]
nn = np.argsort(np.sqrt(np.maximum(sq, 0)), axis=1)[:, : self.k]
```

### 5. Limits

- Prediction costs $O(n)$ per query; KD-trees, ball trees or approximate search (FAISS, HNSW) speed it up.
- **Curse of dimensionality:** in high dimensions all points are roughly equally far apart, and "nearest" loses meaning.
- Irrelevant features add noise to every distance.

## Part B. Naive Bayes

### 1. Bayes' rule

$$p(c \mid x) = \frac{p(x \mid c)\, p(c)}{p(x)} \propto p(c) \prod_{j=1}^{d} p(x_j \mid c)$$

The **naive** assumption: features are independent given the class. That is almost never true, yet the classifier often works well, because only the *ranking* of classes matters, not exact probabilities.

### 2. Variants

| Variant | $p(x_j \mid c)$ | Typical data |
|---|---|---|
| Gaussian | normal distribution | continuous features |
| Multinomial | word counts | text classification |
| Bernoulli | binary presence | short texts, binary features |

Multinomial NB with Laplace smoothing (add 1 to every count) is a strong, very fast baseline for spam filtering and topic classification.

### 3. From scratch

[`GaussianNaiveBayes`](../../mlcourse/naive_bayes.py) stores per-class means and variances and works in **log space** to avoid underflow from multiplying many small numbers. Its probabilities match scikit-learn to $10^{-6}$. On wine it reaches **0.981** without any scaling, trained in a single pass.

## Comparison

| | k-NN | Naive Bayes |
|---|---|---|
| training | none (store data) | one pass, $O(nd)$ |
| prediction | slow, $O(nd)$ per query | fast, $O(Kd)$ |
| needs scaling | yes | no |
| boundary | any shape | simple (quadratic for Gaussian) |
| probabilities | rough (vote shares) | often over-confident |

## Exercises

1. Implement k-NN regression (mean of neighbours) and compare it with linear regression on a sine curve.
2. Add 20 columns of random noise to the wine data. How much does k-NN accuracy drop? Naive Bayes?
3. Implement Multinomial NB with Laplace smoothing and train it on `sklearn.datasets.fetch_20newsgroups` (two categories).
4. Why does Naive Bayes not need feature scaling?

## Further reading

- *The Elements of Statistical Learning*, ch. 13.3 (k-NN), 6.6.3 (Naive Bayes).
- C. Manning et al., *Introduction to Information Retrieval*, ch. 13.
