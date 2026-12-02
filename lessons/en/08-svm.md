# 08. Support Vector Machines

[← 07. k-NN and Naive Bayes](07-knn-naive-bayes.md) · [Contents](../../README.md#syllabus) · Next: [09. Decision Trees →](09-decision-trees.md)

**After this lesson you can:** explain the maximum-margin principle, the role of $C$ and support vectors, train a linear SVM with sub-gradient descent, and use kernels for non-linear data.

---

## 1. Maximum margin

Many hyperplanes separate two classes. An SVM picks the one with the **widest margin**: the largest distance to the nearest points of either class. A wide margin is robust to small perturbations and generalises better.

With labels $y_i \in \{-1, +1\}$ and the boundary $x^\top w + b = 0$, the margin width is $2 / \lVert w \rVert$. The **hard-margin** SVM solves

$$\min_{w, b} \tfrac12 \lVert w \rVert^2 \quad \text{s.t.} \quad y_i (x_i^\top w + b) \ge 1 \;\; \forall i$$

## 2. Soft margin and hinge loss

Real data overlaps, so we allow violations and pay for them:

$$\min_{w, b}\; \tfrac12 \lVert w\rVert^2 + C \sum_i \max\big(0,\; 1 - y_i (x_i^\top w + b)\big)$$

The second term is the **hinge loss**: zero for points correctly classified beyond the margin, growing linearly otherwise. Compare log-loss (Lesson 05): smooth and never exactly zero.

- **Large $C$:** violations are expensive, giving a narrow margin, fewer support vectors and a risk of overfitting.
- **Small $C$:** a wide margin, more violations tolerated, more regularisation.

**Support vectors** are the points on or inside the margin. Only they define the boundary; the other points could move freely without changing it.

![SVM margin and kernels](../../assets/08_svm_margin.png)

From [`examples/08_svm.py`](../../examples/08_svm.py):

```
C=1.0   support vectors=162  margin width=3.05
C=100.0 support vectors= 24  margin width=0.85
```

## 3. From scratch

[`LinearSVM`](../../mlcourse/svm.py) minimises the primal objective by **sub-gradient descent** (the hinge has a kink at 1) with a decaying step $\eta / \sqrt{t}$:

```python
margin = y_signed * (X @ self.coef_ + self.intercept_)
active = margin < 1                     # points that violate the margin
grad_w = self.coef_ - self.C * (y_signed[active, None] * X[active]).sum(0) / n
```

## 4. The kernel trick

Points arranged in two circles cannot be split by a line. Map them to a higher-dimensional space $\phi(x)$ where they can. The dual form of the SVM uses data only through dot products $x_i^\top x_j$, so we can replace them with a **kernel** $K(x_i, x_j) = \phi(x_i)^\top \phi(x_j)$ and never compute $\phi$ explicitly.

| Kernel | $K(x, z)$ | Use |
|---|---|---|
| linear | $x^\top z$ | high-dimensional data, text |
| polynomial | $(\gamma x^\top z + r)^d$ | feature interactions |
| RBF (Gaussian) | $\exp(-\gamma \lVert x - z\rVert^2)$ | default for non-linear problems |

On the circles dataset: linear kernel accuracy **0.58**, RBF **1.00**.

$\gamma$ in RBF sets the reach of each point: large $\gamma$ gives very local, wiggly boundaries (overfitting). Tune $C$ and $\gamma$ together on a log grid.

## 5. In practice

```python
make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
LinearSVC(C=1.0)   # much faster for linear problems on large data
```

- Always scale features.
- Kernel SVMs cost roughly $O(n^2)$–$O(n^3)$: excellent up to tens of thousands of rows, impractical for millions.
- `SVC` has no native probabilities; `probability=True` adds Platt scaling with internal CV (slower).

## 6. Exercises

1. Show that the distance from $x$ to the hyperplane is $|x^\top w + b| / \lVert w \rVert$, and derive the margin width $2 / \lVert w\rVert$.
2. In `08_svm.py`, plot the number of support vectors as a function of $C$ on a log scale.
3. Grid-search $C$ and $\gamma$ for an RBF SVM on `make_moons` and draw the validation-accuracy heat map.
4. Compare hinge loss and log-loss on the same plot as functions of the margin $y \cdot z$.

## Further reading

- C. Cortes, V. Vapnik, *Support-Vector Networks*, 1995.
- *An Introduction to Statistical Learning*, ch. 9.
