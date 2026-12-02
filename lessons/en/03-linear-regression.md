# 03. Linear Regression and Gradient Descent

[← 02. Data Preparation](02-data-preparation.md) · [Contents](../../README.md#syllabus) · Next: [04. Regularisation →](04-regularization.md)

**After this lesson you can:** state the linear model and its loss, solve it in closed form and with gradient descent, implement both in NumPy, and read regression metrics.

---

## 1. The model

$$\hat y = w_1 x_1 + \dots + w_d x_d + b = x^\top w + b$$

Each weight $w_j$ is the change in prediction when feature $j$ grows by one unit and the others stay fixed. Simple, fast, interpretable, and the building block of logistic regression, SVMs and neural networks.

## 2. Loss: mean squared error

$$L(w, b) = \frac{1}{n} \sum_{i=1}^{n} (x_i^\top w + b - y_i)^2$$

Squared error is smooth and convex (one global minimum). It also equals the negative log-likelihood if the noise is Gaussian, so least squares is the maximum-likelihood estimate under that assumption.

## 3. Closed-form solution

Add a column of ones to $X$ to absorb $b$. Setting the gradient to zero gives the **normal equation**:

$$w^* = (X^\top X)^{-1} X^\top y$$

Exact, no hyper-parameters, but costs $O(nd^2 + d^3)$ and fails when $X^\top X$ is singular (duplicated or collinear features). Lesson 04 fixes that with regularisation.

## 4. Gradient descent

Move against the gradient in small steps:

$$\nabla_w L = \frac{2}{n} X^\top (Xw + b - y), \qquad \frac{\partial L}{\partial b} = \frac{2}{n} \sum_i (x_i^\top w + b - y_i)$$

$$w \leftarrow w - \eta\, \nabla_w L, \qquad b \leftarrow b - \eta\, \frac{\partial L}{\partial b}$$

The **learning rate** $\eta$ matters: too small, and convergence is slow; too large, and the loss explodes.

![Effect of the learning rate](../../assets/03_gd_learning_rate.png)

Variants: **stochastic** GD (one example per step) and **mini-batch** GD (a few dozen examples per step) scale to huge datasets and are how neural networks are trained.

**Always standardise features before gradient descent.** With features on different scales the loss surface is a long narrow valley, and one learning rate cannot fit every direction.

## 5. From scratch

[`mlcourse/linear.py`](../../mlcourse/linear.py), core of `LinearRegressionGD.fit`:

```python
for _ in range(self.n_iter):
    residual = X @ self.coef_ + self.intercept_ - y
    grad_w = 2 / n * X.T @ residual + 2 * self.alpha * self.coef_
    grad_b = 2 / n * residual.sum()
    self.coef_ -= self.lr * grad_w
    self.intercept_ -= self.lr * grad_b
```

[`examples/03_linear_regression.py`](../../examples/03_linear_regression.py) on California housing (16,512 training rows):

```
normal equation   test MSE    0.4967   R^2 0.6374
gradient descent  test MSE    0.4967   R^2 0.6374
scikit-learn      test MSE    0.4967   R^2 0.6374
```

All three agree; the test suite checks that our weights match scikit-learn to 4 significant digits.

## 6. Metrics

| Metric | Formula | Read as |
|---|---|---|
| MSE | $\frac1n\sum (y-\hat y)^2$ | punishes large errors; units squared |
| RMSE | $\sqrt{\text{MSE}}$ | typical error in target units |
| MAE | $\frac1n\sum \lvert y-\hat y\rvert$ | robust to outliers |
| $R^2$ | $1 - \frac{\sum (y-\hat y)^2}{\sum (y-\bar y)^2}$ | share of variance explained; 0 = predicting the mean |

## 7. Assumptions and pitfalls

- **Linearity.** Curved relations need transformed or polynomial features.
- **Outliers** pull a squared-loss fit strongly; consider MAE or Huber loss.
- **Multicollinearity** makes individual weights unstable and uninterpretable, even when predictions are fine.
- **Weights are comparable only on standardised features.**
- Correlation is not causation: a weight is not the effect of an intervention.

## 8. Exercises

1. Derive $\nabla_w L$ from the definition of $L$.
2. Run `LinearRegressionGD` with `lr=1.0` on standardised data. What happens to `loss_history_`?
3. Implement mini-batch gradient descent (batch size 32). Plot the loss against the full-batch version.
4. Fit on raw, unscaled California features with GD. How many iterations does it need now?

## Further reading

- G. James et al., *An Introduction to Statistical Learning*, ch. 3.
- T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*, ch. 3.
