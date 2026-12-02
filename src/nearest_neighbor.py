import numpy as np


def fit_standardizer(X_train):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std = np.where(std == 0, 1.0, std)

    return mean, std


def standardize(X, mean, std):
    return (X - mean) / std


def euclidean_distance(X_query, X_train):
    X_query = np.asarray(X_query, dtype=float)
    X_train = np.asarray(X_train, dtype=float)

    distances_squared = (
        np.sum(X_query ** 2, axis=1, keepdims=True)
        + np.sum(X_train ** 2, axis=1)
        - 2 * X_query @ X_train.T
    )

    return np.sqrt(np.maximum(distances_squared, 0))


def cosine_distance(X_query, X_train):
    X_query = np.asarray(X_query, dtype=float)
    X_train = np.asarray(X_train, dtype=float)

    query_norm = np.linalg.norm(X_query, axis=1, keepdims=True)
    train_norm = np.linalg.norm(X_train, axis=1, keepdims=True)

    query_norm = np.where(query_norm == 0, 1, query_norm)
    train_norm = np.where(train_norm == 0, 1, train_norm)

    X_query = X_query / query_norm
    X_train = X_train / train_norm

    similarity = X_query @ X_train.T

    return 1 - np.clip(similarity, -1, 1)

def predict_1nn(X_train, y_train, X_query, metric="euclidean"):
    # Standardize using training statistics
    mean, std = fit_standardizer(X_train)
    X_train = standardize(X_train, mean, std)
    X_query = standardize(X_query, mean, std)

    # Calculate distances
    if metric == "euclidean":
        distances = euclidean_distance(X_query, X_train)

    elif metric == "cosine":
        distances = cosine_distance(X_query, X_train)

    else:
        raise ValueError("Unsupported distance metric")

    # Find the nearest training sample
    nearest_indices = np.argmin(distances, axis=1)

    # Return the corresponding class labels
    return np.asarray(y_train)[nearest_indices]

def predict_knn(X_train, y_train, X_query, k=3, metric="euclidean"):

    if not 1 <= k <= len(X_train):
        raise ValueError("Invalid value of K")

    y_train = np.asarray(y_train)

    # Standardization using TRAIN statistics
    mean, std = fit_standardizer(X_train)
    X_train = standardize(X_train, mean, std)
    X_query = standardize(X_query, mean, std)

    # Calculate distances
    if metric == "euclidean":
        distances = euclidean_distance(X_query, X_train)

    elif metric == "cosine":
        distances = cosine_distance(X_query, X_train)

    else:
        raise ValueError("Unsupported distance metric")

    # Find the K nearest neighbors
    nearest_indices = np.argsort(
        distances, axis=1, kind="stable"
    )[:, :k]

    predictions = []

    for indices in nearest_indices:

        neighbor_labels = y_train[indices]

        # Majority voting
        labels, counts = np.unique(
            neighbor_labels, return_counts=True
        )

        winners = labels[counts == counts.max()]

        # Break ties using the closest neighbor
        for label in neighbor_labels:
            if label in winners:
                predictions.append(label)
                break

    return np.array(predictions)