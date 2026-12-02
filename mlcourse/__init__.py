"""mlcourse: from-scratch NumPy implementations of classic ML algorithms.

Every estimator follows the scikit-learn convention (``fit`` / ``predict``),
so it can be compared side by side with the library version. The code is
written for reading, not for speed.
"""

from mlcourse.cluster import KMeans
from mlcourse.decomposition import PCA
from mlcourse.ensemble import GradientBoostingRegressor, RandomForestClassifier
from mlcourse.linear import LinearRegressionGD, LogisticRegressionGD, RidgeRegression
from mlcourse.metrics import (
    accuracy,
    confusion_matrix,
    f1_score,
    mae,
    mse,
    precision,
    r2_score,
    recall,
    roc_auc,
)
from mlcourse.naive_bayes import GaussianNaiveBayes
from mlcourse.neighbors import KNNClassifier
from mlcourse.preprocessing import StandardScaler, train_test_split
from mlcourse.svm import LinearSVM
from mlcourse.tree import DecisionTreeClassifier, DecisionTreeRegressor

__all__ = [
    "PCA",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GaussianNaiveBayes",
    "GradientBoostingRegressor",
    "KMeans",
    "KNNClassifier",
    "LinearRegressionGD",
    "LinearSVM",
    "LogisticRegressionGD",
    "RandomForestClassifier",
    "RidgeRegression",
    "StandardScaler",
    "accuracy",
    "confusion_matrix",
    "f1_score",
    "mae",
    "mse",
    "precision",
    "r2_score",
    "recall",
    "roc_auc",
    "train_test_split",
]

__version__ = "1.0.0"
