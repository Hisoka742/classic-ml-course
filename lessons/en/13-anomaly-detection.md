# 13. Anomaly Detection

[← 12. Dimensionality Reduction](12-dimensionality-reduction.md) · [Contents](../../README.md#syllabus) · Next: [14. Capstone →](14-capstone.md)

**After this lesson you can:** frame an anomaly-detection problem, apply density-, isolation- and neighbour-based detectors, and evaluate them when anomalies are rare.

---

## 1. The task

Find observations that do not fit the normal pattern: fraudulent transactions, failing sensors, network intrusions, manufacturing defects. Usually:

- anomalies are **rare** (well under 1–5%);
- labels are scarce, late or missing;
- new kinds of anomalies appear that were never seen before.

| Setting | Training data | Approach |
|---|---|---|
| supervised | labelled normal and anomalous | a classifier with imbalance handling (Lessons 05, 06, 10) |
| semi-supervised (novelty) | normal data only | model "normal", flag what does not fit |
| unsupervised (outliers) | unlabelled mix | assume anomalies are few and different |

## 2. Gaussian density model

Fit a distribution to normal data and flag points with low density. With independent Gaussian features:

$$p(x) = \prod_{j=1}^{d} \mathcal N(x_j;\, \mu_j, \sigma_j^2), \qquad \text{anomaly if } p(x) < \varepsilon$$

Transform skewed features first (e.g. $\log$ of amounts) so they look Gaussian. A multivariate Gaussian (full covariance; distance becomes the **Mahalanobis distance**) also captures correlations between features. Choose $\varepsilon$ on a small labelled validation set.

## 3. Isolation Forest

Anomalies are **few and different**, so random splits isolate them quickly. Build random trees that pick a random feature and a random threshold at every node. The average path length to isolate a point is short for anomalies and long for normal points.

Fast, scales to large data, needs no distance metric or scaling, works in high dimensions.

## 4. Local Outlier Factor (LOF)

Compare the local density of a point with the density of its $k$ neighbours. LOF ≈ 1 means a typical point; LOF ≫ 1 means the point is in a much sparser region than its neighbours. Good when density varies across the data. Caveat: a **tight group** of anomalies looks dense to itself; choose `n_neighbors` larger than the expected group size.

## 5. Example

[`examples/13_anomaly_detection.py`](../../examples/13_anomaly_detection.py) simulates 2,000 normal card transactions (amount, hour) and 25 frauds (larger amounts, often at night):

```
fraud share: 1.23%

Gaussian density       ROC AUC 0.988   frauds caught in top-25: 19/25
Isolation Forest       ROC AUC 0.986   frauds caught in top-25: 18/25
Local Outlier Factor   ROC AUC 0.992   frauds caught in top-25: 20/25
```

Evaluate with metrics that suit rare events: precision at the top $k$ (how many of the alerts an analyst can review are real), recall, PR AUC.

## 6. Other approaches

- **Robust statistics:** z-score or IQR rules per feature; simple and surprisingly effective for monitoring.
- **One-Class SVM:** learns a boundary around normal data (Lesson 08 kernels).
- **Reconstruction error:** PCA (Lesson 12) or an autoencoder; normal data reconstructs well, anomalies do not.
- **Time series:** compare with a forecast or a seasonal baseline and flag large residuals.

## 7. Practical advice

- Talk to domain experts: "unusual" is not always "bad", and the most valuable anomalies are the ones that need action.
- Budget alerts: the threshold is set by how many cases a team can review per day.
- Combine detectors with rules and, as labels arrive, move towards a supervised model.
- Monitor drift: "normal" changes over time.

## 8. Exercises

1. Replace the independent Gaussian model with a multivariate one (`np.cov`) and compare ROC AUC.
2. In the example, make frauds a tight cluster (small spread). What happens to LOF with `n_neighbors=10` and `n_neighbors=50`?
3. Use PCA reconstruction error as an anomaly score on the digits dataset, treating one digit as "normal".
4. How would you choose the alert threshold if analysts can review 50 cases per day?

## Further reading

- V. Chandola et al., *Anomaly Detection: A Survey*, ACM Computing Surveys, 2009.
- F. T. Liu et al., *Isolation Forest*, 2008.
- M. Breunig et al., *LOF: Identifying Density-Based Local Outliers*, 2000.
