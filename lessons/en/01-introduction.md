# 01. What Machine Learning Is

[Contents](../../README.md#syllabus) · Next: [02. Data Preparation →](02-data-preparation.md)

**After this lesson you can:** define ML and its main task types, describe the end-to-end workflow, and explain why every model is compared with a baseline on held-out data.

---

## 1. Definition

Arthur Samuel (1959) called machine learning *"the field of study that gives computers the ability to learn without being explicitly programmed."* His checkers program played thousands of games against itself and eventually beat its author.

Tom Mitchell (1997) gave the operational version:

> A program **learns** from experience **E** with respect to task **T** and performance measure **P** if its performance on T, measured by P, improves with E.

| | Spam filter | House prices |
|---|---|---|
| Task T | label an email spam / not spam | predict a sale price |
| Experience E | emails labelled by users | past sales |
| Measure P | share of correctly labelled emails | mean error in roubles |

Instead of writing rules by hand, we choose a **family of functions** (the model) and let an algorithm pick the member that fits the data best.

## 2. Types of learning

| Type | Data | Goal | Examples | Lessons |
|---|---|---|---|---|
| **Supervised** | pairs $(x, y)$ | predict $y$ for new $x$ | price, diagnosis, churn | 03–10 |
| — regression | $y$ is a number | | house price | 03, 04 |
| — classification | $y$ is a category | | spam / not spam | 05, 07–10 |
| **Unsupervised** | only $x$ | find structure | customer segments, compression, fraud | 11–13 |
| Reinforcement | rewards from an environment | learn a policy | games, robotics | out of scope |

## 3. The core idea: generalisation

A model is useful only if it works on **data it has never seen**. Memorising the training set is easy (a lookup table does it) and worthless. Everything in this course, from regularisation to cross-validation, exists to measure and improve generalisation.

This is why data is split:

- **training set**: the model learns from it;
- **validation set** (or cross-validation): we choose models and hyper-parameters;
- **test set**: touched **once**, at the very end, to report the final quality.

## 4. The workflow

```
question → data → split → baseline → features & model → validation → test once → deploy & monitor
```

1. **Frame the question.** What decision will the prediction support? What error costs more?
2. **Get and inspect data** (Lesson 02).
3. **Split** before looking too closely, so the test set stays honest.
4. **Baseline.** The simplest possible predictor: the mean for regression, the most frequent class for classification.
5. **Model and features**, compared via validation (Lessons 03–10, 06).
6. **Test once** and report.
7. **Deploy and monitor**: data drifts, and quality decays over time.

## 5. In practice

[`examples/01_ml_workflow.py`](../../examples/01_ml_workflow.py) runs the full loop on the breast-cancer dataset:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
```

```
baseline accuracy (always 'benign'): 0.629
logistic regression accuracy:        0.986
```

The model is good because it beats 0.629, not because 0.986 "looks high". On a dataset with 99% negatives, 0.99 accuracy can mean the model learned nothing.

## 6. Common mistakes

- Evaluating on the training data.
- No baseline, so there is nothing to compare against.
- Tuning on the test set; it then stops being a test set.
- Choosing a metric that does not match the real cost of errors (Lesson 06).

## 7. Exercises

1. For a fraud detector, a film recommender and a weather forecast, write down T, E and P.
2. Classify each as regression, classification, clustering or anomaly detection: predicting tomorrow's temperature; grouping news by topic; deciding whether a transaction is fraudulent; flagging a broken sensor.
3. In `01_ml_workflow.py` replace the strategy with `"stratified"`. Why does the baseline score change between runs?

## Further reading

- A. Samuel, *Some Studies in Machine Learning Using the Game of Checkers*, IBM J. R&D, 1959.
- T. Mitchell, *Machine Learning*, 1997, ch. 1.
- The original short article that grew into this course: [`docs/original-article.pdf`](../../docs/original-article.pdf).
