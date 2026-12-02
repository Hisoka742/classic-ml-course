# 06. Model Evaluation: Metrics, Validation and Leakage

[← 05. Logistic Regression](05-logistic-regression.md) · [Contents](../../README.md#syllabus) · Next: [07. k-NN and Naive Bayes →](07-knn-naive-bayes.md)

**After this lesson you can:** pick a metric that matches the business cost, estimate quality with cross-validation, and spot data leakage before it embarrasses you.

---

## 1. The confusion matrix

| | predicted 0 | predicted 1 |
|---|---|---|
| **actual 0** | TN | FP (false alarm) |
| **actual 1** | FN (miss) | TP |

| Metric | Formula | Question it answers |
|---|---|---|
| Accuracy | $\frac{TP + TN}{n}$ | how often are we right? |
| Precision | $\frac{TP}{TP + FP}$ | when we say "positive", how often is it true? |
| Recall (TPR) | $\frac{TP}{TP + FN}$ | what share of positives do we find? |
| F1 | $\frac{2PR}{P + R}$ | balance of precision and recall |
| ROC AUC | $P(\text{score}_{+} > \text{score}_{-})$ | ranking quality, threshold-free |
| PR AUC | area under precision–recall | ranking quality when positives are rare |

All of them are implemented in [`mlcourse/metrics.py`](../../mlcourse/metrics.py); ROC AUC uses the Mann–Whitney formulation and is tested against scikit-learn.

## 2. Accuracy lies on imbalanced data

With 3.5% positives, "always negative" scores 96.5% accuracy and catches nothing. Use recall/precision, PR AUC, or a cost-weighted metric.

![ROC and PR curves](../../assets/06_roc_pr.png)

The ROC curve can look excellent on rare-event data, because the false-positive *rate* stays small even when false positives outnumber true ones. The PR curve shows that directly.

**Choose the metric from the decision.** Medical screening: recall. Spam filter: precision (losing a real email hurts). Ranking or credit scoring: ROC AUC / Gini ($= 2 \cdot \text{AUC} - 1$).

## 3. Validation schemes

- **Hold-out:** one train/validation split. Fast, but noisy on small data.
- **k-fold CV:** split into $k$ folds, train on $k-1$, validate on the remaining one, average. $k = 5$ or $10$.
- **Stratified k-fold:** keeps the class ratio in every fold. Default for classification.
- **Group k-fold:** all rows of one patient or customer stay in the same fold.
- **Time-series split:** always train on the past, validate on the future. Never shuffle temporal data.
- **Nested CV:** an inner loop tunes hyper-parameters, an outer loop estimates the quality of the whole procedure.

Report the mean **and** the spread: `0.930 ± 0.009` says much more than `0.93`.

## 4. Data leakage

Leakage means information from validation or test data, or from the future, gets into training. The result is great offline scores and a model that fails in production.

[`examples/06_model_evaluation.py`](../../examples/06_model_evaluation.py) builds **pure noise**: 100 samples, 10,000 random features, random labels. The true accuracy is 50%.

```
selection outside CV (leak): 87%   <- looks like a great model
selection inside pipeline:   47%   <- the truth
```

Selecting the 20 "best" features using **all** labels, then cross-validating, finds features that correlate with the validation labels by chance. Putting the selection inside a `Pipeline` removes the leak.

Typical sources:

- scaling, imputing, feature selection or target encoding fitted before the split;
- features computed with future information (e.g. "total purchases this year" for a prediction made in March);
- duplicates or the same entity in both train and test;
- shuffled time series.

## 5. Hyper-parameter search

```python
search = GridSearchCV(pipeline, {"m__C": [0.01, 0.1, 1, 10]},
                      cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc")
search.fit(X_dev, y_dev)
```

`RandomizedSearchCV` covers large spaces better than a grid for the same budget. The CV score of the best configuration is slightly optimistic, because we picked the maximum; the untouched test set gives the honest number.

## 6. Exercises

1. Compute precision, recall and F1 by hand for TP = 40, FP = 10, FN = 20, TN = 930.
2. Repeat the leakage experiment with `k=20` selected out of 100 features instead of 10,000. Is the gap smaller? Why?
3. Use `TimeSeriesSplit` on a dataset with a date column and compare it with shuffled k-fold.
4. Why does ROC AUC not change when you multiply all scores by 2 or apply any increasing function?

## Further reading

- scikit-learn user guide: *Cross-validation*, *Metrics and scoring*.
- S. Kaufman et al., *Leakage in Data Mining: Formulation, Detection, and Avoidance*, 2012.
