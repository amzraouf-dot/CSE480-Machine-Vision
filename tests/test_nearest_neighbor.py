import numpy as np

from src.nearest_neighbor import (
    fit_standardizer,
    standardize,
    euclidean_distance,
    cosine_distance,
    predict_1nn
)


def test_standardization():
    X = np.array([[1, 10], [2, 20], [3, 30]])

    mean, std = fit_standardizer(X)
    X_scaled = standardize(X, mean, std)

    assert np.allclose(X_scaled.mean(axis=0), 0)
    assert np.allclose(X_scaled.std(axis=0), 1)


def test_constant_feature():
    X = np.array([[1, 5], [2, 5], [3, 5]])

    mean, std = fit_standardizer(X)
    X_scaled = standardize(X, mean, std)

    assert np.allclose(X_scaled[:, 1], 0)


def test_euclidean_distance():
    A = np.array([[0, 0]])
    B = np.array([[3, 4], [6, 8]])

    assert np.allclose(euclidean_distance(A, B), [[5, 10]])


def test_cosine_distance():
    A = np.array([[1, 0]])
    B = np.array([[1, 0], [0, 1], [-1, 0]])

    assert np.allclose(cosine_distance(A, B), [[0, 1, 2]])


def test_1nn():
    X_train = np.array([[1, 2], [2, 3], [8, 9], [9, 10]])
    y_train = np.array([0, 0, 1, 1])
    X_query = np.array([[1.5, 2.5], [8.5, 9.5]])

    for metric in ["euclidean", "cosine"]:
        predictions = predict_1nn(X_train, y_train, X_query, metric)

        assert np.array_equal(predictions, [0, 1])

from src.nearest_neighbor import predict_knn


def test_knn():
    X_train = np.array([
        [1, 2], [2, 3], [3, 4],
        [8, 9], [9, 10], [10, 11]
    ])

    y_train = np.array([0, 0, 0, 1, 1, 1])
    X_query = np.array([[2, 3], [9, 10]])

    for metric in ["euclidean", "cosine"]:
        predictions = predict_knn(
            X_train, y_train, X_query,
            k=3, metric=metric
        )

        assert np.array_equal(predictions, [0, 1])


def test_knn_tie_breaking():
    X_train = np.array([[0], [1], [3], [4]])
    y_train = np.array([0, 0, 1, 1])
    X_query = np.array([[2.8]])

    predictions = predict_knn(
        X_train, y_train, X_query,
        k=4, metric="euclidean"
    )

    assert np.array_equal(predictions, [1])