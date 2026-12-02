# 02. Data Preparation and Feature Engineering

[← 01. Introduction](01-introduction.md) · [Contents](../../README.md#syllabus) · Next: [03. Linear Regression →](03-linear-regression.md)

**After this lesson you can:** explore a dataset, handle missing values and categories, scale features, and build a preprocessing pipeline that does not leak information.

---

## 1. Exploratory data analysis (EDA)

Before modelling, answer:

- **Shape and types.** How many rows and columns? Numeric, categorical, dates, text?
- **Target.** Distribution, skew, class balance.
- **Missing values.** How many, and are they random? "Missing" is often informative in itself.
- **Outliers and errors.** A 300 m² studio, a negative age.
- **Relations.** Correlations with the target, duplicated or near-identical features.

```python
df.info(); df.describe(); df.isna().sum()
df["target"].value_counts(normalize=True)
df.corr(numeric_only=True)["target"].sort_values()
```

## 2. Missing values

| Strategy | When |
|---|---|
| drop rows | few rows affected, missing at random |
| median / mode imputation | default for numeric / categorical |
| constant + indicator column | when the fact of missingness carries signal |
| model-based (KNN, iterative) | strong relations between features |

Imputation statistics are **learned on the training data only**.

## 3. Categorical features

- **One-hot encoding:** one binary column per category. Safe default for linear models and k-NN.
- **Ordinal encoding:** integers. Fine for trees, or when categories are truly ordered (S < M < L).
- **Target encoding:** replace a category with the mean target. Powerful for high-cardinality features, but must be computed out-of-fold or it leaks the target.

## 4. Scaling

Models based on distances or gradients (k-NN, SVM, linear models trained with gradient descent, PCA) are sensitive to scale. Trees are not.

- **Standardisation:** $z = \dfrac{x - \mu}{\sigma}$ (zero mean, unit variance). Implemented in [`mlcourse/preprocessing.py`](../../mlcourse/preprocessing.py).
- **Min–max:** $\dfrac{x - \min}{\max - \min}$ into $[0, 1]$.
- **Log transform** for skewed positive values (prices, incomes, counts).

Lesson 07 shows the effect: k-NN on the wine dataset scores **0.64 without scaling and 0.96 with it**, because the `proline` feature (up to 1680) drowns out everything else.

## 5. Feature engineering

Often worth more than a fancier model:

- ratios and differences: price per m², debt-to-income;
- dates: day of week, month, "days since";
- aggregates: a customer's mean purchase, count of transactions in the last 7 days;
- domain knowledge: BMI from height and weight;
- interactions and polynomial terms for linear models (Lesson 05).

## 6. Pipelines: the leak-free way

Every preprocessing step that **learns** something (a mean, a vocabulary, a category list) must be fitted inside each training fold. A `Pipeline` guarantees it:

```python
preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
])
model = Pipeline([("prep", preprocess), ("reg", Ridge(alpha=1.0))])
cross_val_score(model, X, y, cv=5, scoring="r2")
```

[`examples/02_data_preparation.py`](../../examples/02_data_preparation.py) builds a synthetic flat-price dataset with missing floors and a district column:

```
5-fold R^2: 0.930 +/- 0.009
  num__area              +3.264
  cat__district_center   +2.394
  cat__district_north    -1.697
```

## 7. Common mistakes

- Scaling or imputing on the full dataset before splitting (leakage, Lesson 06).
- One-hot encoding an ID column with thousands of values.
- Forgetting `handle_unknown="ignore"`, so production crashes on a new category.
- Dropping outliers that are real and exactly what you need to predict.

## 8. Exercises

1. In `02_data_preparation.py`, replace the median imputer with `SimpleImputer(strategy="constant", fill_value=-1, add_indicator=True)`. Does R² change? Why might the indicator help on real data?
2. Add a feature `area_per_room`. Does it help the linear model?
3. Explain why `StandardScaler` should not be fitted on the test set, even though it does not use labels.

## Further reading

- scikit-learn user guide: *Preprocessing data*, *Column Transformer*.
- A. Zheng, A. Casari, *Feature Engineering for Machine Learning*, O'Reilly, 2018.
