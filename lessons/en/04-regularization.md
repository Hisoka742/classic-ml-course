# 04. Overfitting, Bias–Variance and Regularisation

[← 03. Linear Regression](03-linear-regression.md) · [Contents](../../README.md#syllabus) · Next: [05. Logistic Regression →](05-logistic-regression.md)

**After this lesson you can:** recognise under- and overfitting, explain the bias–variance trade-off, and use L1/L2 penalties to control model complexity.

---

## 1. Under- and overfitting

[`examples/04_regularization.py`](../../examples/04_regularization.py) fits polynomials of increasing degree to 20 noisy points from $\sin(2\pi x)$:

![Bias-variance](../../assets/04_bias_variance.png)

- **Underfitting** (degree 1–2): high error on train *and* test. The model is too simple.
- **Good fit** (degree 3): lowest test error.
- **Overfitting** (degree 10+): training error keeps falling, test error rises. The model memorises noise.

Training error always decreases with complexity. **Only held-out error tells you when to stop.**

## 2. Bias–variance decomposition

For squared loss, the expected test error at a point decomposes as

$$\mathbb{E}\big[(y - \hat f(x))^2\big] = \underbrace{\big(f(x) - \mathbb{E}\hat f(x)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\hat f(x)}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}$$

- **Bias**: error from wrong assumptions (a line fitted to a sine).
- **Variance**: sensitivity to the particular training sample.
- **Noise**: irreducible.

Simple models have high bias and low variance, flexible models the opposite. More data lowers variance; regularisation trades a little bias for much less variance.

## 3. Ridge (L2)

$$L = \frac1n \lVert Xw + b - y \rVert^2 + \alpha \lVert w \rVert_2^2, \qquad w^* = (X^\top X + \alpha I)^{-1} X^\top y$$

- shrinks all weights towards zero, never exactly to zero;
- makes $X^\top X + \alpha I$ always invertible, fixing collinearity;
- the intercept is not penalised; features must be standardised so the penalty is fair.

Implemented in closed form in [`RidgeRegression`](../../mlcourse/linear.py) and tested against scikit-learn for several $\alpha$. On the degree-15 polynomial:

```
ridge alpha=1e-08  test MSE 0.334
ridge alpha=0.001  test MSE 0.239
ridge alpha=1      test MSE 0.200
```

## 4. Lasso (L1) and Elastic Net

$$L = \frac1n \lVert Xw + b - y \rVert^2 + \alpha \lVert w \rVert_1$$

The L1 penalty has corners at zero, so many weights become **exactly zero**: built-in feature selection. In the example, Lasso keeps 3 of 16 polynomial terms. When features are correlated, Lasso picks one of them somewhat arbitrarily; **Elastic Net** mixes L1 and L2 to keep groups together.

| | Ridge (L2) | Lasso (L1) |
|---|---|---|
| weights | small, all non-zero | sparse |
| correlated features | shares weight between them | picks one |
| solution | closed form | iterative (coordinate descent) |

## 5. Choosing $\alpha$

$\alpha$ is a **hyper-parameter**: not learned from the training loss, chosen on validation data.

```python
from sklearn.linear_model import RidgeCV
RidgeCV(alphas=np.logspace(-4, 3, 30)).fit(X_train, y_train).alpha_
```

Search on a logarithmic grid. Other ways to regularise: fewer features, more data, early stopping in gradient descent, and limiting depth in trees (Lesson 09).

## 6. Exercises

1. Plot the Ridge coefficient path: each weight as a function of $\alpha$ on a log scale.
2. Show that Ridge with $\alpha \to \infty$ predicts the mean of $y$.
3. Generate 100 samples with 200 features, 5 of them informative. Compare OLS, Ridge and Lasso test error. Which recovers the 5 true features?
4. Increase the number of training points in `04_regularization.py` to 200. What happens to the overfitting curve, and why?

## Further reading

- *An Introduction to Statistical Learning*, ch. 2.2 and 6.2.
- R. Tibshirani, *Regression Shrinkage and Selection via the Lasso*, 1996.
