# 09. Decision Trees

[← 08. Support Vector Machines](08-svm.md) · [Contents](../../README.md#syllabus) · Next: [10. Ensembles →](10-ensembles.md)

**After this lesson you can:** explain how CART grows a tree, compute impurity and information gain, implement a tree from scratch, and control its complexity.

---

## 1. Idea

A tree asks a sequence of yes/no questions about features and reaches a leaf with a prediction. A depth-2 tree learned on iris ([`examples/09_decision_trees.py`](../../examples/09_decision_trees.py)):

```
|--- petal width (cm) <= 0.80
|   |--- class: 0
|--- petal width (cm) >  0.80
|   |--- petal width (cm) <= 1.75
|   |   |--- class: 1
|   |--- petal width (cm) >  1.75
|   |   |--- class: 2
```

Readable by a human, no scaling needed, handles non-linear relations and feature interactions naturally.

## 2. Impurity

A good split makes children **purer** than the parent. With class shares $p_k$ in a node:

| Criterion | Formula | Used by |
|---|---|---|
| Gini | $G = 1 - \sum_k p_k^2$ | CART (default) |
| Entropy | $H = -\sum_k p_k \log_2 p_k$ | ID3, C4.5 |
| Variance | $\frac1n \sum (y_i - \bar y)^2$ | regression trees |

The gain of a split into left and right children:

$$\Delta = I(\text{parent}) - \frac{n_L}{n} I(L) - \frac{n_R}{n} I(R)$$

**Example.** A node has 10 cats and 10 dogs: $G = 1 - 0.5^2 - 0.5^2 = 0.5$. A split gives (9 cats, 1 dog) and (1 cat, 9 dogs), each with $G = 1 - 0.81 - 0.01 = 0.18$. Gain $= 0.5 - 0.18 = 0.32$.

## 3. The CART algorithm

Greedy, top-down:

1. For every feature and every threshold between consecutive sorted values, compute the gain.
2. Take the best split, partition the data, recurse on both children.
3. Stop when a node is pure, too small, or the maximum depth is reached. A leaf predicts the majority class (or the mean, for regression).

Greedy means locally optimal: finding the globally best tree is NP-hard.

## 4. From scratch

[`mlcourse/tree.py`](../../mlcourse/tree.py) implements both `DecisionTreeClassifier` (Gini) and `DecisionTreeRegressor` (variance) with `max_depth`, `min_samples_split`, `min_samples_leaf` and `max_features` (needed by random forests in Lesson 10). The tests check that it reaches the same accuracy as scikit-learn on iris for every depth, and that the regression tree gives identical predictions.

```python
for j in features:
    order = np.argsort(X[:, j])
    xs, ys = X[order, j], y[order]
    for i in range(self.min_samples_leaf, n - self.min_samples_leaf + 1):
        if xs[i] == xs[i - 1]:
            continue
        child = (i * self._impurity(ys[:i]) + (n - i) * self._impurity(ys[i:])) / n
        gain = parent - child
```

## 5. Overfitting and pruning

An unrestricted tree grows until every leaf is pure and **memorises** the training set:

![Tree depth](../../assets/09_tree_depth.png)

On breast cancer, training accuracy hits 1.000 at depth 7 while test accuracy peaks around depth 4–6. Controls:

- **pre-pruning:** `max_depth`, `min_samples_leaf`, `min_impurity_decrease`;
- **post-pruning:** cost-complexity pruning (`ccp_alpha`) grows a full tree, then removes branches whose gain does not justify the extra leaves.

## 6. Strengths and weaknesses

| Strengths | Weaknesses |
|---|---|
| interpretable rules | high variance: a small data change can change the whole tree |
| no scaling, mixed feature types | axis-aligned splits: diagonal boundaries need many steps |
| captures interactions | greedy, not globally optimal |
| fast prediction | cannot extrapolate beyond the training range (regression) |

The high variance is exactly what ensembles fix in the next lesson.

## 7. Exercises

1. Compute the entropy-based gain for the cats/dogs example.
2. Train a regression tree on $y = \sin x$ with depths 1, 3 and 10, and plot the step-shaped predictions.
3. Use `cost_complexity_pruning_path` and choose `ccp_alpha` by cross-validation.
4. Rotate a 2-D dataset by 45°. How does the tree depth needed for the same accuracy change?

## Further reading

- L. Breiman et al., *Classification and Regression Trees*, 1984.
- *An Introduction to Statistical Learning*, ch. 8.1.
