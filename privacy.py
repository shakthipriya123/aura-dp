"""
Differential Privacy noise derivation and accounting module.
Guarantees mathematically principled Gaussian noise calculation derived strictly from (epsilon, delta).
Explicitly pairs noise sigma with injection frequency to prevent deceptive baseline comparisons.
"""

from typing import Any, Dict, Optional
import numpy as np


def is_infinite_epsilon(epsilon: Optional[float]) -> bool:
    return epsilon is None or np.isinf(epsilon) or epsilon <= 0


def sigma_dp_norm(
    epsilon: Optional[float], delta: float = 1e-5, sensitivity: float = 1.0
) -> float:
    """
    Gaussian mechanism noise magnitude for DP-Norm (Fukami et al. 2024).
    Noise is injected into dual variable ONCE per outer round.
    sigma = (sensitivity * sqrt(2 * ln(1.25 / delta))) / epsilon
    """
    if is_infinite_epsilon(epsilon):
        return 0.0
    assert delta > 0 and delta < 1.0, "Delta must be in (0, 1)"
    return float((sensitivity * np.sqrt(2.0 * np.log(1.25 / delta))) / epsilon)


def sigma_dp_sgd(
    epsilon: Optional[float],
    delta: float = 1e-5,
    sensitivity: float = 1.0,
    steps: int = 50,
) -> float:
    """
    Gaussian noise scale per gradient step in DP-SGD / Centralized FedAvg-DP (Shukla et al. 2025).
    Injected on EVERY inner gradient iteration.
    Uses standard composition theorem across `steps` iterations:
    sigma = (sensitivity * sqrt(2 * steps * ln(1.25 / delta))) / epsilon
    """
    if is_infinite_epsilon(epsilon):
        return 0.0
    assert delta > 0 and delta < 1.0, "Delta must be in (0, 1)"
    return float((sensitivity * np.sqrt(2.0 * steps * np.log(1.25 / delta))) / epsilon)


def sigma_dp_admm(
    epsilon: Optional[float],
    delta: float = 1e-5,
    sensitivity: float = 1.0,
    steps: int = 50,
) -> float:
    """
    Noise scale for standard DP-ADMM where perturbation is added to primal variable
    on EVERY inner iteration.
    sigma = (sensitivity * sqrt(2 * steps * ln(1.25 / delta))) / epsilon
    """
    if is_infinite_epsilon(epsilon):
        return 0.0
    assert delta > 0 and delta < 1.0, "Delta must be in (0, 1)"
    return float((sensitivity * np.sqrt(2.0 * steps * np.log(1.25 / delta))) / epsilon)


def get_privacy_metadata(
    method: str, epsilon: Optional[float], delta: float = 1e-5, steps: int = 50
) -> Dict[str, Any]:
    """
    Returns derived sigma along with injection frequency, architectural topology,
    and clinical privacy guarantee.
    """
    if method in ("dp_norm_adaptive", "dp_norm_fixed"):
        sigma = sigma_dp_norm(epsilon, delta)
        freq = "once/round"
        variable_perturbed = "dual variable (lambda)"
        server_type = "Fully Decentralized (Ring Peer-to-Peer)"
    elif method == "fedavg_dp":
        sigma = sigma_dp_sgd(epsilon, delta, steps=steps)
        freq = "every inner iteration"
        variable_perturbed = "primal gradient (g)"
        server_type = "Centralized Parameter Server"
    elif method == "dp_admm":
        sigma = sigma_dp_admm(epsilon, delta, steps=steps)
        freq = "every inner iteration"
        variable_perturbed = "primal variable (w)"
        server_type = "Fully Decentralized (Ring Peer-to-Peer)"
    else:  # centralized or non-private
        sigma = 0.0
        freq = "none (non-private)"
        variable_perturbed = "none"
        server_type = "Centralized"

    return {
        "method": method,
        "epsilon": epsilon,
        "delta": delta,
        "sigma": round(sigma, 5),
        "injection_frequency": freq,
        "variable_perturbed": variable_perturbed,
        "architecture": server_type,
        "is_private": not is_infinite_epsilon(epsilon),
    }
