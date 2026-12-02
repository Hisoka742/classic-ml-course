# 10. Ensembles: Bagging, Random Forests and Gradient Boosting

[← 09. Decision Trees](09-decision-trees.md) · [Contents](../../README.md#syllabus) · Next: [11. Clustering →](11-clustering.md)

**After this lesson you can:** explain why averaging many models helps, implement a random forest and gradient boosting from scratch, and tune the libraries that win most tabular-data competitions.

---

## 1. Why ensembles work

Average $M$ models, each with variance $\sigma^2$ and pairwise correlation $\rho$:

$$\operatorname{Var}(\bar f) = \rho\,\sigma^2 + \frac{1 - \rho}{M}\,\sigma^2$$

More models remove the second term; **less correlated** models lower the first. Ensembles are about making many decent, *different* models.

## 2. Bagging and random forests

**Bagging** (bootstrap aggregating): train each tree on a bootstrap sample (n rows drawn with replacement), then vote or average. Deep trees have low bias and high variance, which is exactly what averaging fixes.

A **random forest** adds one trick: at every split, consider only a random subset of features (typically $\sqrt d$). This decorrelates the trees further.

**Out-of-bag (OOB) estimate:** each bootstrap leaves out about 37% of rows ($(1 - 1/n)^n \to e^{-1}$). Predicting each row with the trees that did not see it gives a free validation score.

[`RandomForestClassifier`](../../mlcourse/ensemble.py), from scratch on top of our own trees. From [`examples/10_ensembles.py`](../../examples/10_ensembles.py):

```
single deep tree:          0.936
random forest (ours, 60):  0.959   OOB estimate 0.947
HistGradientBoosting (sk): 0.959
```

Random forests rarely overfit as trees are added, need little tuning, and give feature importances, though impurity-based importances are biased towards high-cardinality features. Prefer **permutation importance**.

## 3. Boosting

Bagging trains models **in parallel** to reduce variance. Boosting trains them **in sequence**, each fixing the errors of the previous ones, and reduces mainly bias. It uses shallow trees (depth 3–8).

### Gradient boosting

Build an additive model $F_M(x) = F_0 + \eta \sum_{m=1}^{M} h_m(x)$. At step $m$:

1. compute the negative gradient of the loss at current predictions, the **pseudo-residuals** $r_i = -\partial L(y_i, F)/\partial F$;
2. fit a small tree $h_m$ to $r$;
3. update $F_m = F_{m-1} + \eta\, h_m$.

For squared loss, $r_i = y_i - F(x_i)$: each tree literally fits the residuals. Other losses (log-loss, Huber, quantile) change only step 1.

[`GradientBoostingRegressor`](../../mlcourse/ensemble.py), core loop:

```python
for _ in range(self.n_estimators):
    residual = y - pred
    tree = DecisionTreeRegressor(max_depth=self.max_depth).fit(X, residual)
    pred += self.learning_rate * tree.predict(X)
```

### Learning rate vs number of trees

![Boosting learning rate](../../assets/10_boosting_lr.png)

```
boosting lr=1.0 : best test MSE 6.49 at 7 trees
boosting lr=0.3 : best test MSE 2.43 at 56 trees
boosting lr=0.05: best test MSE 2.29 at 199 trees
```

Smaller steps need more trees but generalise better. Unlike random forests, boosting **does** overfit with too many trees: use **early stopping** on a validation set.

## 4. Modern libraries

| Library | Distinctive features |
|---|---|
| XGBoost | second-order gradients, built-in L1/L2, sparse-aware |
| LightGBM | histogram splits, leaf-wise growth, very fast on large data |
| CatBoost | ordered target statistics for categoricals, symmetric trees, strong defaults |
| sklearn `HistGradientBoosting*` | LightGBM-style, no extra dependency |

Key hyper-parameters, in order of importance: `learning_rate` + number of trees (with early stopping), tree depth / number of leaves, `min_child_samples`, row and column subsampling, L2 regularisation.

On tabular data, gradient boosting is usually the strongest single model family; on images, audio and text, neural networks win.

## 5. Other ensembles

- **AdaBoost:** re-weights misclassified examples; a historical precursor of gradient boosting.
- **Stacking:** a meta-model learns how to combine predictions of different model families; it must be trained on out-of-fold predictions.
- **Simple averaging** of a forest, a boosting model and a linear model is often a cheap gain.

## 6. Exercises

1. Show that the probability a given row is never drawn in a bootstrap of size $n$ tends to $e^{-1} \approx 0.37$.
2. Plot random-forest test accuracy against the number of trees (1 to 200). Does it ever go down?
3. Add early stopping to `mlcourse.GradientBoostingRegressor`: stop when validation loss has not improved for 20 rounds.
4. Train CatBoost, LightGBM and XGBoost on the same data with default settings and compare quality and training time.

## Further reading

- L. Breiman, *Random Forests*, 2001.
- J. Friedman, *Greedy Function Approximation: A Gradient Boosting Machine*, 2001.
- T. Chen, C. Guestrin, *XGBoost*, 2016; L. Prokhorenkova et al., *CatBoost*, 2018.
