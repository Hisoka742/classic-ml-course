# Classic Machine Learning: A Complete Course

[![CI](https://github.com/Hisoka742/Article-Introduction-to-Machine-Learning/actions/workflows/ci.yml/badge.svg)](https://github.com/Hisoka742/Article-Introduction-to-Machine-Learning/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Lessons](https://img.shields.io/badge/lessons-14-orange)
![Languages](https://img.shields.io/badge/EN%20%7C%20RU-bilingual-purple)

**English** · [Русский](README.ru.md)

A practical course on classic machine learning, from linear regression to gradient boosting, clustering and anomaly detection. Every lesson combines **intuition, math, a from-scratch NumPy implementation and a scikit-learn workflow**, with runnable code and exercises. Available in English and Russian.

![Bias-variance trade-off](assets/04_bias_variance.png)

## What makes it different

- **Built from scratch, verified against scikit-learn.** The [`mlcourse`](mlcourse) package implements 15 algorithms in plain NumPy: linear, ridge and logistic regression, k-NN, Naive Bayes, a linear SVM, CART trees, a random forest, gradient boosting, k-means, PCA and the standard metrics. [20 tests](tests) check each one against the scikit-learn reference.
- **Real numbers, not hand-waving.** Every result quoted in a lesson comes from a script in [`examples/`](examples) that you can rerun.
- **Honest evaluation throughout.** Baselines, leak-free pipelines, cross-validation and a test set touched once. Lesson 06 shows a leaky pipeline reaching **87% accuracy on pure noise**.
- **Bilingual.** Each lesson exists in [English](lessons/en) and [Russian](lessons/ru) with the same structure.

## Syllabus

| # | Lesson | Key ideas | Code |
|---|---|---|---|
| 01 | [What Machine Learning Is](lessons/en/01-introduction.md) | task types, generalisation, workflow, baselines | [script](examples/01_ml_workflow.py) |
| 02 | [Data Preparation](lessons/en/02-data-preparation.md) | EDA, missing values, encoding, scaling, pipelines | [script](examples/02_data_preparation.py) |
| 03 | [Linear Regression](lessons/en/03-linear-regression.md) | least squares, normal equation, gradient descent, metrics | [script](examples/03_linear_regression.py) · [impl](mlcourse/linear.py) |
| 04 | [Regularisation](lessons/en/04-regularization.md) | overfitting, bias–variance, Ridge, Lasso | [script](examples/04_regularization.py) |
| 05 | [Logistic Regression](lessons/en/05-logistic-regression.md) | sigmoid, log-loss, thresholds, softmax | [script](examples/05_logistic_regression.py) · [impl](mlcourse/linear.py) |
| 06 | [Model Evaluation](lessons/en/06-model-evaluation.md) | precision/recall, ROC/PR, cross-validation, leakage | [script](examples/06_model_evaluation.py) · [impl](mlcourse/metrics.py) |
| 07 | [k-NN and Naive Bayes](lessons/en/07-knn-naive-bayes.md) | distances, curse of dimensionality, Bayes' rule | [script](examples/07_knn_naive_bayes.py) · [impl](mlcourse/neighbors.py) |
| 08 | [Support Vector Machines](lessons/en/08-svm.md) | maximum margin, hinge loss, kernels | [script](examples/08_svm.py) · [impl](mlcourse/svm.py) |
| 09 | [Decision Trees](lessons/en/09-decision-trees.md) | Gini, entropy, CART, pruning | [script](examples/09_decision_trees.py) · [impl](mlcourse/tree.py) |
| 10 | [Ensembles](lessons/en/10-ensembles.md) | bagging, random forest, gradient boosting, XGBoost/CatBoost | [script](examples/10_ensembles.py) · [impl](mlcourse/ensemble.py) |
| 11 | [Clustering](lessons/en/11-clustering.md) | k-means++, choosing k, DBSCAN, hierarchical, GMM | [script](examples/11_clustering.py) · [impl](mlcourse/cluster.py) |
| 12 | [Dimensionality Reduction](lessons/en/12-dimensionality-reduction.md) | PCA via SVD, explained variance, t-SNE, UMAP | [script](examples/12_dimensionality_reduction.py) · [impl](mlcourse/decomposition.py) |
| 13 | [Anomaly Detection](lessons/en/13-anomaly-detection.md) | Gaussian density, Isolation Forest, LOF | [script](examples/13_anomaly_detection.py) |
| 14 | [Capstone Project](lessons/en/14-capstone.md) | end-to-end model selection, threshold choice, reporting | [script](examples/14_capstone.py) |

Each lesson follows the same structure: goals → intuition → math → from scratch → in practice → pitfalls → exercises → further reading.

## Quick start

```bash
git clone https://github.com/Hisoka742/Article-Introduction-to-Machine-Learning.git
cd Article-Introduction-to-Machine-Learning
pip install -e ".[dev]"

pytest                                  # 20 tests against scikit-learn
cd examples && python 03_linear_regression.py
```

Use the from-scratch models exactly like scikit-learn ones:

```python
import mlcourse as mc
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = mc.train_test_split(X, y, test_size=0.25, stratify=True, random_state=0)
forest = mc.RandomForestClassifier(n_estimators=60, random_state=0).fit(X_tr, y_tr)
print(mc.accuracy(y_te, forest.predict(X_te)), forest.oob_score_)
```

## Repository layout

```
lessons/en, lessons/ru   14 lessons in each language
mlcourse/                from-scratch NumPy implementations
examples/                one runnable script per lesson; writes figures to assets/
tests/                   checks every implementation against scikit-learn
assets/                  figures used in the lessons
docs/                    the original introductory article this course grew from
```

## Prerequisites

Python and NumPy basics, school-level calculus (derivatives) and linear algebra (vectors, matrix multiplication), and basic probability. No prior ML experience is needed.

## Recommended books

- G. James, D. Witten, T. Hastie, R. Tibshirani, *An Introduction to Statistical Learning*, free online.
- T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*.
- C. Bishop, *Pattern Recognition and Machine Learning*.
- A. Géron, *Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow*.

## Author

**Salman Atmania**, student of the *Artificial Intelligence and Data Science* programme at Saint Petersburg State University.
[GitHub](https://github.com/Hisoka742) · [Portfolio](https://hisoka742.github.io)

Corrections and suggestions are welcome as issues or pull requests.

## License

Code and text are released under the [MIT License](LICENSE).
