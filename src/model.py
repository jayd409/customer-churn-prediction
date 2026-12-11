import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def _with_bias(X):
    return np.hstack([np.ones((len(X), 1)), X])

def train_model(X, y, lr=0.1, epochs=3000):
    """Logistic regression from scratch (batch gradient descent).

    Features are standardised with the training-set mean and std; the same
    scaling is applied at prediction time.
    """
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    Xb = _with_bias((X - mean) / std)
    theta = np.zeros(Xb.shape[1])
    m = len(y)

    for _ in range(epochs):
        h = sigmoid(Xb @ theta)
        grad = (Xb.T @ (h - y)) / m
        theta -= lr * grad

    return theta, mean, std

def predict(X, theta, mean, std):
    """Predict churn probability"""
    return sigmoid(_with_bias((X - mean) / std) @ theta)

def auc_score(y_true, y_pred):
    """Simple AUC approximation via trapezoid rule"""
    sorted_idx = np.argsort(y_pred)[::-1]
    y_sorted = y_true[sorted_idx]

    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos

    tpr = np.cumsum(y_sorted) / n_pos
    fpr = np.cumsum(1 - y_sorted) / n_neg

    auc = (np.trapezoid if hasattr(np, 'trapezoid') else np.trapz)(tpr, fpr)
    return auc
