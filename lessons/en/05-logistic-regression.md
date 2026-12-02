# 05. Logistic Regression and Classification

[← 04. Regularisation](04-regularization.md) · [Contents](../../README.md#syllabus) · Next: [06. Model Evaluation →](06-model-evaluation.md)

**After this lesson you can:** turn a linear score into a probability, derive and minimise log-loss, choose a decision threshold, and extend the model to non-linear boundaries and many classes.

---

## 1. From scores to probabilities

A linear score $z = x^\top w + b$ can be any real number. The **sigmoid** squeezes it into $(0, 1)$:

$$p(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

Equivalently, the model is linear in the **log-odds**: $\log \frac{p}{1-p} = x^\top w + b$. A weight $w_j$ multiplies the odds by $e^{w_j}$ per unit of $x_j$.

## 2. Loss: log-loss (cross-entropy)

Maximum likelihood for Bernoulli labels gives

$$L(w, b) = -\frac1n \sum_i \big[y_i \log p_i + (1 - y_i)\log(1 - p_i)\big]$$

Confident wrong answers are punished hard: predicting $p = 0.01$ for a true positive costs $-\log 0.01 \approx 4.6$. The loss is convex, and its gradient has the same shape as in linear regression:

$$\nabla_w L = \frac1n X^\top (p - y)$$

There is no closed form, so we use gradient descent ([`LogisticRegressionGD`](../../mlcourse/linear.py)). The sigmoid is implemented in a numerically stable way so large $|z|$ does not overflow.

## 3. The decision threshold

The model outputs a probability; a decision needs a threshold $t$: predict 1 if $p \ge t$. The default 0.5 is rarely right. From [`examples/05_logistic_regression.py`](../../examples/05_logistic_regression.py), malignant tumours as the positive class:

```
threshold  precision  recall
   0.1       0.722    0.981
   0.3       0.962    0.943
   0.5       1.000    0.943
   0.7       1.000    0.868
   0.9       1.000    0.755
```

Lower thresholds catch more cancers (higher recall) at the cost of more false alarms. In screening, a missed cancer is far worse, so we choose a low threshold. Choose it on validation data, never on the test set (Lesson 14).

## 4. Non-linear boundaries

The boundary $x^\top w + b = 0$ is a straight line (hyperplane). For curved classes, add features: squares, products, cubes.

![Logistic regression boundary](../../assets/05_logistic_boundary.png)

The model stays linear in its parameters, so the optimisation stays convex. Add L2 regularisation (`alpha`), because polynomial features overfit fast.

## 5. More than two classes

- **One-vs-rest:** train $K$ binary models, pick the most confident.
- **Softmax (multinomial):** $p(y = k \mid x) = \dfrac{e^{z_k}}{\sum_j e^{z_j}}$ with cross-entropy loss. This is the default in scikit-learn and the last layer of most classification neural networks.

## 6. In practice

```python
clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)[:, 1]
```

In scikit-learn, `C` is the **inverse** of regularisation strength: smaller `C` means a stronger penalty.

## 7. Pitfalls

- Perfectly separable data: without regularisation the weights grow forever.
- Probabilities from a heavily regularised or re-weighted model may be miscalibrated; check with a calibration curve.
- `class_weight="balanced"` helps with imbalance, but changes the meaning of the probabilities.

## 8. Exercises

1. Derive $\nabla_w L$ using $\sigma'(z) = \sigma(z)(1 - \sigma(z))$.
2. Train on separable data with `alpha=0` and watch $\lVert w \rVert$ over iterations.
3. Implement softmax regression and test it on the iris dataset (3 classes).
4. On the breast-cancer data, find the largest threshold that keeps recall ≥ 0.98.

## Further reading

- *An Introduction to Statistical Learning*, ch. 4.
- C. Bishop, *Pattern Recognition and Machine Learning*, ch. 4.3.
