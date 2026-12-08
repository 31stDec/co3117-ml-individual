"""W15. Multinomial logistic (softmax) regression.

Interface (Appendix A):
    softmax(Z) -> P                        row-wise; must not overflow for logits of size 1e3
    softmax_loss_grad(W, b, X, y, reg=0.0) -> (loss, dW, db)
        W (d, K), b (K,), y integer labels in [0, K). loss = mean cross-entropy
        + (reg / 2) * sum(W ** 2); dW, db are its exact gradients.
    class SoftmaxRegression(lr=0.1, reg=0.0, max_iter=500, seed=0)
        fit(X, y) -> self; predict_proba(X) -> (n, K); predict(X) -> labels
"""
import numpy as np


def softmax(Z):
    Z = np.asarray(Z, dtype=float)
    Z_shift = Z - np.max(Z, axis=-1, keepdims=True)
    exp_Z = np.exp(Z_shift)
    return exp_Z / np.sum(exp_Z, axis=-1, keepdims=True)


def softmax_loss_grad(W, b, X, y, reg=0.0):
    X = np.asarray(X, dtype=float)
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)
    y = np.asarray(y, dtype=int)
    n = X.shape[0]

    Z = X @ W + b
    Z_shift = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z_shift)
    sum_exp = np.sum(exp_Z, axis=1, keepdims=True)
    P = exp_Z / sum_exp

    log_probs = Z_shift[np.arange(n), y] - np.log(sum_exp[:, 0])
    loss = float(-np.mean(log_probs) + 0.5 * reg * np.sum(W ** 2))

    dZ = P.copy()
    dZ[np.arange(n), y] -= 1.0
    dZ /= n
    dW = X.T @ dZ + reg * W
    db = np.sum(dZ, axis=0)
    return loss, dW, db


class SoftmaxRegression:
    def __init__(self, lr=0.1, reg=0.0, max_iter=500, seed=0):
        self.lr, self.reg, self.max_iter, self.seed = lr, reg, max_iter, seed
        self.W = None
        self.b = None
        self.classes_ = None
        self.loss_history_ = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        d, k = X.shape[1], len(self.classes_)
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0.0, 0.01, size=(d, k))
        self.b = np.zeros(k, dtype=float)
        self.loss_history_ = []

        for _ in range(self.max_iter):
            loss, dW, db = softmax_loss_grad(self.W, self.b, X, y_idx, reg=self.reg)
            self.W -= self.lr * dW
            self.b -= self.lr * db
            self.loss_history_.append(loss)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return softmax(X @ self.W + self.b)

    def predict(self, X):
        idx = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[idx]
