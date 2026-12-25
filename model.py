"""
Shared Logistic Regression model core for fair comparison across all federated algorithms.
Provides numerically stable loss, batch gradients, per-sample gradients, and L2 clipping.
"""

from typing import Tuple
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function clipped to [-35.0, 35.0]."""
    z_clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def predict_proba(w: np.ndarray, b: float, X: np.ndarray) -> np.ndarray:
    """Compute predicted probabilities P(y=1 | X)."""
    return sigmoid(np.dot(X, w) + b)


def predict(w: np.ndarray, b: float, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Predict binary class labels {0, 1}."""
    return (predict_proba(w, b, X) >= threshold).astype(np.int32)


def loss(w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray, l2_reg: float = 1e-4) -> float:
    """
    Binary Cross-Entropy loss with L2 weight regularization.
    """
    p = predict_proba(w, b, X)
    eps = 1e-12
    p = np.clip(p, eps, 1.0 - eps)
    bce = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    reg = 0.5 * l2_reg * np.sum(w**2)
    return float(bce + reg)


def gradient(
    w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray, l2_reg: float = 1e-4
) -> Tuple[np.ndarray, float]:
    """
    Compute standard full-batch gradients for weights and bias.
    """
    n_samples = len(y)
    if n_samples == 0:
        return np.zeros_like(w), 0.0
    p = predict_proba(w, b, X)
    err = p - y
    grad_w = (np.dot(X.T, err) / n_samples) + l2_reg * w
    grad_b = float(np.mean(err))
    return grad_w, grad_b


def per_sample_gradients(
    w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute individual gradient vectors for each training sample (used in DP clipping).
    Returns:
        grad_w_samples: shape (N, d)
        grad_b_samples: shape (N,)
    """
    p = predict_proba(w, b, X)
    err = (p - y)[:, np.newaxis]  # shape (N, 1)
    grad_w_samples = err * X      # shape (N, d)
    grad_b_samples = (p - y)      # shape (N,)
    return grad_w_samples, grad_b_samples


def clip_gradients(
    grad_w_samples: np.ndarray, grad_b_samples: np.ndarray, clip_bound: float = 1.0
) -> Tuple[np.ndarray, float]:
    """
    Clip per-sample gradients to maximum L2 norm `clip_bound` and average.
    ||g_i||_2 = sqrt(||g_w_i||^2 + g_b_i^2)
    """
    n_samples = len(grad_b_samples)
    if n_samples == 0:
        return np.zeros(grad_w_samples.shape[1]), 0.0

    norms = np.sqrt(
        np.sum(grad_w_samples**2, axis=1) + grad_b_samples**2
    )
    scale = np.minimum(1.0, clip_bound / np.maximum(norms, 1e-8))

    clipped_w = grad_w_samples * scale[:, np.newaxis]
    clipped_b = grad_b_samples * scale

    avg_grad_w = np.mean(clipped_w, axis=0)
    avg_grad_b = float(np.mean(clipped_b))
    return avg_grad_w, avg_grad_b
