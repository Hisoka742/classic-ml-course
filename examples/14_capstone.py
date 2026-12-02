"""Lesson 14 capstone: an end-to-end, leak-free model selection on a real dataset.

Pipeline -> several model families -> cross-validated hyper-parameter search
-> one final evaluation on an untouched test set -> error analysis.
"""

import numpy as np
from _common import header
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

header("14 - Capstone: breast cancer diagnosis")
data = load_breast_cancer()
X, y = data.data, 1 - data.target  # positive class = malignant
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=0)

candidates = {
    "logistic": (Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=5000))]),
                 {"m__C": [0.01, 0.1, 1, 10]}),
    "svm_rbf": (Pipeline([("sc", StandardScaler()), ("m", SVC(probability=True, random_state=0))]),
                {"m__C": [0.3, 1, 3, 10], "m__gamma": ["scale", 0.01]}),
    "random_forest": (RandomForestClassifier(n_estimators=300, random_state=0),
                      {"max_depth": [None, 6], "min_samples_leaf": [1, 3]}),
    "grad_boosting": (HistGradientBoostingClassifier(random_state=0),
                      {"learning_rate": [0.05, 0.1], "max_depth": [None, 3]}),
}

results = {}
for name, (model, grid) in candidates.items():
    search = GridSearchCV(model, grid, cv=cv, scoring="roc_auc", n_jobs=-1).fit(X_dev, y_dev)
    results[name] = search
    print(f"{name:<14s} CV ROC AUC {search.best_score_:.4f}  best {search.best_params_}")

best_name = max(results, key=lambda k: results[k].best_score_)
best = results[best_name].best_estimator_
print(f"\nselected by CV: {best_name}. Test set is used exactly once, now:")
proba = best.predict_proba(X_test)[:, 1]

# screening: choose the threshold on the dev set (via CV predictions), never on test
dev_proba = cross_val_predict(best, X_dev, y_dev, cv=cv, method="predict_proba")[:, 1]
thresholds = np.linspace(0.05, 0.95, 91)
recalls = [((dev_proba >= t) & (y_dev == 1)).sum() / y_dev.sum() for t in thresholds]
threshold = max(t for t, r in zip(thresholds, recalls) if r >= 0.98)
pred = (proba >= threshold).astype(int)

print(f"test ROC AUC: {roc_auc_score(y_test, proba):.4f}   threshold for >=98% dev recall: {threshold:.2f}")
print(classification_report(y_test, pred, target_names=["benign", "malignant"], digits=3))
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
print(f"missed cancers (FN): {fn}   false alarms (FP): {fp}")
