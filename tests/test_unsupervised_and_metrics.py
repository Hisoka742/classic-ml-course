import numpy as np
import pytest
from sklearn import cluster, datasets, decomposition, metrics

import mlcourse as mc


def test_kmeans_recovers_blobs():
    X, y = datasets.make_blobs(n_samples=400, centers=4, cluster_std=0.8, random_state=1)
    km = mc.KMeans(n_clusters=4, random_state=0).fit(X)
    sk = cluster.KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
    assert metrics.adjusted_rand_score(y, km.labels_) > 0.95
    assert km.inertia_ == pytest.approx(sk.inertia_, rel=1e-3)
    np.testing.assert_array_equal(km.predict(X), km.labels_)


def test_kmeans_inertia_decreases_with_k():
    X, _ = datasets.make_blobs(n_samples=300, centers=3, random_state=2)
    inertias = [mc.KMeans(k, random_state=0).fit(X).inertia_ for k in range(1, 7)]
    assert inertias == sorted(inertias, reverse=True)


def test_pca_matches_sklearn():
    X, _ = datasets.load_wine(return_X_y=True)
    X = mc.StandardScaler().fit_transform(X)
    ours = mc.PCA(3).fit(X)
    sk = decomposition.PCA(3).fit(X)
    np.testing.assert_allclose(ours.explained_variance_ratio_, sk.explained_variance_ratio_, rtol=1e-8)
    np.testing.assert_allclose(np.abs(ours.transform(X)), np.abs(sk.transform(X)), atol=1e-8)


def test_pca_full_reconstruction():
    X, _ = datasets.load_iris(return_X_y=True)
    pca = mc.PCA(4).fit(X)
    np.testing.assert_allclose(pca.inverse_transform(pca.transform(X)), X, atol=1e-10)


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    scores = y * 0.6 + rng.random(500)
    pred = (scores > 0.8).astype(int)
    assert mc.accuracy(y, pred) == pytest.approx(metrics.accuracy_score(y, pred))
    assert mc.precision(y, pred) == pytest.approx(metrics.precision_score(y, pred))
    assert mc.recall(y, pred) == pytest.approx(metrics.recall_score(y, pred))
    assert mc.f1_score(y, pred) == pytest.approx(metrics.f1_score(y, pred))
    assert mc.roc_auc(y, scores) == pytest.approx(metrics.roc_auc_score(y, scores))
    np.testing.assert_array_equal(mc.confusion_matrix(y, pred), metrics.confusion_matrix(y, pred))

    t, p = rng.normal(size=100), rng.normal(size=100)
    assert mc.mse(t, p) == pytest.approx(metrics.mean_squared_error(t, p))
    assert mc.mae(t, p) == pytest.approx(metrics.mean_absolute_error(t, p))
    assert mc.r2_score(t, p) == pytest.approx(metrics.r2_score(t, p))


def test_stratified_split_keeps_class_ratio():
    y = np.array([0] * 90 + [1] * 10)
    X = np.arange(100)[:, None]
    _, _, ytr, yte = mc.train_test_split(X, y, test_size=0.2, random_state=0, stratify=True)
    assert len(yte) == 20 and yte.sum() == 2 and ytr.sum() == 8


def test_scaler_uses_train_statistics_only():
    tr, te = np.array([[0.0], [2.0]]), np.array([[4.0]])
    sc = mc.StandardScaler().fit(tr)
    assert sc.transform(te)[0, 0] == pytest.approx(3.0)
    np.testing.assert_allclose(sc.inverse_transform(sc.transform(te)), te)
