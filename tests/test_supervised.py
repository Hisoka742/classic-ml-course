"""Each from-scratch estimator must match (or come close to) scikit-learn."""

import numpy as np
import pytest
from sklearn import datasets, linear_model, naive_bayes, neighbors, tree
from sklearn.ensemble import GradientBoostingRegressor as SkGBR
from sklearn.ensemble import RandomForestClassifier as SkRF

import mlcourse as mc


@pytest.fixture(scope="module")
def regression():
    X, y = datasets.make_regression(n_samples=300, n_features=5, noise=10, random_state=0)
    X = mc.StandardScaler().fit_transform(X)
    return mc.train_test_split(X, y, test_size=0.25, random_state=0)


@pytest.fixture(scope="module")
def binary():
    X, y = datasets.load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = mc.train_test_split(X, y, test_size=0.25, random_state=0, stratify=True)
    scaler = mc.StandardScaler().fit(Xtr)
    return scaler.transform(Xtr), scaler.transform(Xte), ytr, yte


def test_linear_regression_gd_matches_ols(regression):
    Xtr, _, ytr, _ = regression
    ours = mc.LinearRegressionGD(lr=0.1, n_iter=5000).fit(Xtr, ytr)
    sk = linear_model.LinearRegression().fit(Xtr, ytr)
    np.testing.assert_allclose(ours.coef_, sk.coef_, rtol=1e-4)
    assert ours.intercept_ == pytest.approx(sk.intercept_, rel=1e-4)
    assert all(np.diff(ours.loss_history_) <= 1e-9), "loss must not increase"


@pytest.mark.parametrize("alpha", [0.0, 1.0, 50.0])
def test_ridge_matches_sklearn(regression, alpha):
    Xtr, _, ytr, _ = regression
    ours = mc.RidgeRegression(alpha=alpha).fit(Xtr, ytr)
    sk = linear_model.Ridge(alpha=alpha).fit(Xtr, ytr)
    np.testing.assert_allclose(ours.coef_, sk.coef_, rtol=1e-8)
    assert ours.intercept_ == pytest.approx(sk.intercept_)


def test_ridge_shrinks_weights(regression):
    Xtr, _, ytr, _ = regression
    norms = [np.linalg.norm(mc.RidgeRegression(alpha=a).fit(Xtr, ytr).coef_) for a in (0, 10, 100, 1000)]
    assert norms == sorted(norms, reverse=True)


def test_logistic_regression(binary):
    Xtr, Xte, ytr, yte = binary
    ours = mc.LogisticRegressionGD(lr=0.1, n_iter=3000, alpha=0.01).fit(Xtr, ytr)
    sk = linear_model.LogisticRegression(max_iter=5000).fit(Xtr, ytr)
    assert mc.accuracy(yte, ours.predict(Xte)) >= mc.accuracy(yte, sk.predict(Xte)) - 0.03
    assert mc.roc_auc(yte, ours.predict_proba(Xte)[:, 1]) > 0.98
    np.testing.assert_allclose(ours.predict_proba(Xte).sum(1), 1.0)


def test_knn_matches_sklearn(binary):
    Xtr, Xte, ytr, _ = binary
    for weights in ("uniform", "distance"):
        ours = mc.KNNClassifier(k=7, weights=weights).fit(Xtr, ytr).predict(Xte)
        sk = neighbors.KNeighborsClassifier(7, weights=weights).fit(Xtr, ytr).predict(Xte)
        assert np.mean(ours == sk) >= 0.99


def test_gaussian_nb_matches_sklearn():
    X, y = datasets.load_iris(return_X_y=True)
    ours = mc.GaussianNaiveBayes().fit(X, y)
    sk = naive_bayes.GaussianNB().fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(X), sk.predict_proba(X), atol=1e-6)


def test_linear_svm(binary):
    Xtr, Xte, ytr, yte = binary
    svm = mc.LinearSVM(C=1.0, lr=0.1, n_iter=3000).fit(Xtr, ytr)
    assert mc.accuracy(yte, svm.predict(Xte)) > 0.95
    assert 0 < len(svm.support_) < len(ytr)


def test_decision_tree_matches_sklearn():
    X, y = datasets.load_iris(return_X_y=True)
    for depth in (1, 2, 3, None):
        ours = mc.DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y)
        sk = tree.DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y)
        assert mc.accuracy(y, ours.predict(X)) == pytest.approx(mc.accuracy(y, sk.predict(X)))
    full = mc.DecisionTreeClassifier().fit(X, y)
    assert mc.accuracy(y, full.predict(X)) == 1.0  # an unpruned tree memorises


def test_decision_tree_regressor():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 6, (200, 1))
    y = np.sin(X[:, 0]) + rng.normal(0, 0.1, 200)
    ours = mc.DecisionTreeRegressor(max_depth=4).fit(X, y)
    sk = tree.DecisionTreeRegressor(max_depth=4).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), sk.predict(X), atol=1e-9)


def test_random_forest(binary):
    Xtr, Xte, ytr, yte = binary
    rf = mc.RandomForestClassifier(n_estimators=25, random_state=0).fit(Xtr, ytr)
    sk = SkRF(n_estimators=25, random_state=0).fit(Xtr, ytr)
    acc = mc.accuracy(yte, rf.predict(Xte))
    assert acc >= mc.accuracy(yte, sk.predict(Xte)) - 0.04
    assert 0.85 < rf.oob_score_ <= 1.0


def test_gradient_boosting(regression):
    Xtr, Xte, ytr, yte = regression
    gb = mc.GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3).fit(Xtr, ytr)
    sk = SkGBR(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=0).fit(Xtr, ytr)
    assert all(np.diff(gb.train_loss_) <= 1e-9), "training loss must fall every stage"
    assert mc.r2_score(yte, gb.predict(Xte)) == pytest.approx(mc.r2_score(yte, sk.predict(Xte)), abs=0.03)
    *_, last = gb.staged_predict(Xte)
    np.testing.assert_allclose(last, gb.predict(Xte))
