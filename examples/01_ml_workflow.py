"""Lesson 01: the whole ML workflow in 30 lines.

Question -> data -> split -> baseline -> model -> evaluate on held-out data.
"""

from _common import header
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

header("01 - ML workflow: is a tumour malignant?")
X, y = load_breast_cancer(return_X_y=True)
print(f"data: {X.shape[0]} patients, {X.shape[1]} features, {y.mean():.0%} benign")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)

print(f"baseline accuracy (always 'benign'): {baseline.score(X_test, y_test):.3f}")
print(f"logistic regression accuracy:        {model.score(X_test, y_test):.3f}")
print("A model is only useful if it clearly beats the trivial baseline.")
