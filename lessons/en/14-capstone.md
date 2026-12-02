# 14. Capstone: An End-to-End Project

[← 13. Anomaly Detection](13-anomaly-detection.md) · [Contents](../../README.md#syllabus)

**Goal:** combine everything into one honest, reproducible project: a pipeline, several model families, cross-validated tuning, a decision threshold chosen for the real cost of errors, a single final test, and error analysis.

---

## 1. Problem

Predict whether a breast tumour is **malignant** from 30 measurements of cell nuclei (Wisconsin Diagnostic Breast Cancer, 569 patients). A missed cancer (false negative) is much worse than a false alarm, which leads to a further test. Requirement: **recall ≥ 98%** on malignant cases, then as few false alarms as possible.

## 2. Protocol

```
data → split off a 20% test set (stratified, never touched until the end)
     → on the remaining 80% ("dev"):
         for each model family: GridSearchCV with 5-fold stratified CV, metric ROC AUC
         choose the family with the best CV score
         choose the threshold from out-of-fold dev predictions (recall ≥ 0.98)
     → evaluate once on test → error analysis
```

Every preprocessing step lives inside a `Pipeline`, so it is re-fitted in every fold (Lesson 06).

## 3. Model families

| Family | Lesson | Searched hyper-parameters |
|---|---|---|
| logistic regression + scaling | 05 | `C` |
| RBF SVM + scaling | 08 | `C`, `gamma` |
| random forest (300 trees) | 10 | `max_depth`, `min_samples_leaf` |
| histogram gradient boosting | 10 | `learning_rate`, `max_depth` |

## 4. Results

From [`examples/14_capstone.py`](../../examples/14_capstone.py):

```
logistic       CV ROC AUC 0.9951  best {'m__C': 0.1}
svm_rbf        CV ROC AUC 0.9945  best {'m__C': 3, 'm__gamma': 0.01}
random_forest  CV ROC AUC 0.9868  best {'max_depth': None, 'min_samples_leaf': 1}
grad_boosting  CV ROC AUC 0.9917  best {'learning_rate': 0.1, 'max_depth': 3}

selected by CV: logistic. Test set is used exactly once, now:
test ROC AUC: 0.9977   threshold for >=98% dev recall: 0.23

              precision    recall  f1-score   support
      benign      0.985     0.931     0.957        72
   malignant      0.891     0.976     0.932        42

missed cancers (FN): 1   false alarms (FP): 5
```

## 5. Discussion

- **A simple model won.** On 569 rows with well-designed features, regularised logistic regression beats the boosted trees. More complex is not automatically better; always include a strong simple model.
- **The threshold matters as much as the model choice.** At the default 0.5 the model misses 2 cancers with 0 false alarms; at 0.23 it misses 1 with 5 false alarms. That trade matches the stated costs.
- **The threshold was chosen on dev data**, using out-of-fold predictions. Tuning it on the test set would make the reported numbers optimistic.
- **Test recall is 0.976, just under the 0.98 target:** one missed case among 42. With this little data, a single patient moves recall by 2.4 points. Report the uncertainty, for example with a bootstrap confidence interval, instead of a single number.

## 6. Reporting checklist

- [ ] The question, the metric and why it matches the cost of errors
- [ ] The data: source, size, class balance, known limitations
- [ ] The split protocol; the test set used once
- [ ] A baseline and at least two model families
- [ ] Hyper-parameter search inside cross-validation
- [ ] Final metrics with uncertainty (bootstrap or CV spread)
- [ ] Error analysis: which cases fail, and why
- [ ] Reproducibility: fixed seeds, pinned versions, one command to rerun

## 7. Your turn

Pick a dataset (suggestions below) and produce the full checklist in a notebook or script:

- **Regression:** California housing; predict `log(price)` and report RMSE in the original units.
- **Imbalanced classification:** *Credit Card Fraud* (Kaggle); report PR AUC and precision at the top 100.
- **Clustering:** *Online Retail* (UCI); RFM features → customer segments with plain-language descriptions.

Bonus: add a bootstrap confidence interval for the test metric, permutation feature importance, and a calibration plot.

## Where to go next

- Deep learning: neural networks, CNNs for images, transformers for text.
- Time-series forecasting.
- MLOps: experiment tracking, model serving, monitoring for drift.
- Interpretability: SHAP values, partial dependence plots.
