"""
Baseline models and algorithms for empirical comparison:
1. Centralized (upper bound reference, pooled data)
2. Single-Node Isolated (lower bound reference, no collaboration)
3. FedAvg-DP (Shukla et al. 2025, centralized server + per-sample DP-SGD)
4. DP-ADMM (Decentralized ADMM with primal noise injection on every inner iteration)
"""

from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from dp_norm import ring_neighbors
from model import (
    clip_gradients,
    gradient,
    per_sample_gradients,
    predict_proba,
)
from privacy import sigma_dp_admm, sigma_dp_sgd


def train_centralized(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_rounds: int = 50,
    lr: float = 0.05,
    log_round_callback: Optional[Callable[..., None]] = None,
    run_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Centralized pooled Logistic Regression (Upper Bound Reference).
    All hospital data pooled into one central repository (violates privacy boundary, for reference only).
    """
    d_features = X_train.shape[1]
    w = np.zeros(d_features, dtype=np.float64)
    b = 0.0
    round_history = []

    for r in range(1, n_rounds + 1):
        grad_w, grad_b = gradient(w, b, X_train, y_train)
        w -= lr * grad_w
        b -= lr * grad_b

        primal_norm = float(np.sqrt(np.sum(w**2) + b**2))
        probs_test = predict_proba(w, b, X_test)
        preds_test = (probs_test >= 0.5).astype(np.int32)
        test_acc = float(np.mean(preds_test == y_test))

        entry = {
            "round": r,
            "dual_norm": 0.0,
            "primal_norm": round(primal_norm, 5),
            "alpha_value": 0.0,
            "test_accuracy": round(test_acc, 5),
        }
        round_history.append(entry)

        if log_round_callback and run_id is not None:
            log_round_callback(
                run_id=run_id,
                round_number=r,
                hospital_id=None,
                dual_norm=0.0,
                primal_norm=entry["primal_norm"],
                alpha_value=0.0,
                test_accuracy=entry["test_accuracy"],
            )

    return {
        "w": w,
        "b": b,
        "round_history": round_history,
        "requires_central_server": True,
    }


def train_single_node(
    node_datasets: List[Dict[str, Any]],
    node_id: int,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_rounds: int = 50,
    lr: float = 0.05,
    log_round_callback: Optional[Callable[..., None]] = None,
    run_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Isolated Single Node Training (Lower Bound Reference).
    Demonstrates model performance when a hospital refuses to participate in federated learning.
    """
    node = next((d for d in node_datasets if d["node_id"] == node_id), node_datasets[0])
    X_node, y_node = node["X"], node["y"]
    d_features = X_node.shape[1]
    w = np.zeros(d_features, dtype=np.float64)
    b = 0.0
    round_history = []

    for r in range(1, n_rounds + 1):
        grad_w, grad_b = gradient(w, b, X_node, y_node)
        w -= lr * grad_w
        b -= lr * grad_b

        primal_norm = float(np.sqrt(np.sum(w**2) + b**2))
        probs_test = predict_proba(w, b, X_test)
        preds_test = (probs_test >= 0.5).astype(np.int32)
        test_acc = float(np.mean(preds_test == y_test))

        entry = {
            "round": r,
            "dual_norm": 0.0,
            "primal_norm": round(primal_norm, 5),
            "alpha_value": 0.0,
            "test_accuracy": round(test_acc, 5),
        }
        round_history.append(entry)

        if log_round_callback and run_id is not None:
            log_round_callback(
                run_id=run_id,
                round_number=r,
                hospital_id=node_id,
                dual_norm=0.0,
                primal_norm=entry["primal_norm"],
                alpha_value=0.0,
                test_accuracy=entry["test_accuracy"],
            )

    return {
        "w": w,
        "b": b,
        "round_history": round_history,
        "requires_central_server": False,
    }


def train_fedavg_dp(
    node_datasets: List[Dict[str, Any]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_rounds: int = 50,
    inner_steps: int = 3,
    epsilon: Optional[float] = 1.9,
    delta: float = 1e-5,
    clip_bound: float = 1.0,
    lr: float = 0.05,
    log_round_callback: Optional[Callable[..., None]] = None,
    run_id: Optional[int] = None,
    active_node_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Centralized FedAvg with DP-SGD Gradient Perturbation (Shukla et al. 2025).
    TAG: requires_central_server = True
    Noise injected into clipped gradients on EVERY inner iteration.
    """
    if active_node_ids is not None:
        active_nodes = [d for d in node_datasets if d["node_id"] in active_node_ids]
    else:
        active_nodes = node_datasets

    if not active_nodes:
        raise ValueError("No active nodes available for FedAvg-DP.")

    d_features = active_nodes[0]["X"].shape[1]
    w_global = np.zeros(d_features, dtype=np.float64)
    b_global = 0.0

    total_steps = n_rounds * inner_steps
    sigma = sigma_dp_sgd(epsilon, delta=delta, sensitivity=clip_bound, steps=total_steps)

    round_history = []

    for r in range(1, n_rounds + 1):
        local_weights = []
        local_biases = []

        for node in active_nodes:
            w_local = np.copy(w_global)
            b_local = b_global
            X_local, y_local = node["X"], node["y"]

            for step in range(inner_steps):
                grad_w_samples, grad_b_samples = per_sample_gradients(
                    w_local, b_local, X_local, y_local
                )
                clipped_grad_w, clipped_grad_b = clip_gradients(
                    grad_w_samples, grad_b_samples, clip_bound=clip_bound
                )

                if sigma > 0.0:
                    noise_w = np.random.normal(
                        0.0, sigma / np.sqrt(len(y_local)), size=d_features
                    )
                    noise_b = float(
                        np.random.normal(0.0, sigma / np.sqrt(len(y_local)))
                    )
                    clipped_grad_w += noise_w
                    clipped_grad_b += noise_b

                w_local -= lr * clipped_grad_w
                b_local -= lr * clipped_grad_b

            local_weights.append(w_local)
            local_biases.append(b_local)

        # Central server model aggregation
        w_global = np.mean(local_weights, axis=0)
        b_global = float(np.mean(local_biases))

        primal_norm = float(np.sqrt(np.sum(w_global**2) + b_global**2))
        probs_test = predict_proba(w_global, b_global, X_test)
        preds_test = (probs_test >= 0.5).astype(np.int32)
        test_acc = float(np.mean(preds_test == y_test))

        entry = {
            "round": r,
            "dual_norm": 0.0,
            "primal_norm": round(primal_norm, 5),
            "alpha_value": 0.0,
            "test_accuracy": round(test_acc, 5),
        }
        round_history.append(entry)

        if log_round_callback and run_id is not None:
            log_round_callback(
                run_id=run_id,
                round_number=r,
                hospital_id=None,
                dual_norm=0.0,
                primal_norm=entry["primal_norm"],
                alpha_value=0.0,
                test_accuracy=entry["test_accuracy"],
            )

    return {
        "w": w_global,
        "b": b_global,
        "round_history": round_history,
        "requires_central_server": True,
    }


def train_dp_admm(
    node_datasets: List[Dict[str, Any]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_rounds: int = 50,
    inner_steps: int = 3,
    epsilon: Optional[float] = 1.9,
    delta: float = 1e-5,
    lr: float = 0.05,
    penalty_beta: float = 0.1,
    dual_lr_gamma: float = 0.1,
    log_round_callback: Optional[Callable[..., None]] = None,
    run_id: Optional[int] = None,
    active_node_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Decentralized DP-ADMM baseline.
    TAG: requires_central_server = False
    CRITICAL MECHANISTIC DIFFERENCE: Adds DP noise to PRIMAL variables on EVERY inner iteration,
    without dual shrinkage damping. Demonstrates rapid norm explosion compared to DP-Norm.
    """
    if active_node_ids is not None:
        active_nodes = [d for d in node_datasets if d["node_id"] in active_node_ids]
    else:
        active_nodes = node_datasets

    if not active_nodes:
        raise ValueError("No active nodes for DP-ADMM.")

    active_ids = [d["node_id"] for d in active_nodes]
    topology = ring_neighbors(active_ids)
    d_features = active_nodes[0]["X"].shape[1]

    w_nodes = {nid: np.zeros(d_features, dtype=np.float64) for nid in active_ids}
    b_nodes = {nid: 0.0 for nid in active_ids}

    edges: List[Tuple[int, int]] = []
    seen = set()
    for u in active_ids:
        for v in topology.get(u, []):
            edge = (min(u, v), max(u, v))
            if edge not in seen:
                seen.add(edge)
                edges.append(edge)

    lambda_weights = {edge: np.zeros(d_features, dtype=np.float64) for edge in edges}
    lambda_bias = {edge: 0.0 for edge in edges}

    total_steps = n_rounds * inner_steps
    sigma = sigma_dp_admm(epsilon, delta=delta, sensitivity=1.0, steps=total_steps)

    round_history = []

    for round_num in range(1, n_rounds + 1):
        for k in range(inner_steps):
            new_w_nodes = {}
            new_b_nodes = {}

            for node in active_nodes:
                nid = node["node_id"]
                X_local = node["X"]
                y_local = node["y"]

                grad_w, grad_b = gradient(w_nodes[nid], b_nodes[nid], X_local, y_local)

                coupling_w = np.zeros(d_features, dtype=np.float64)
                coupling_b = 0.0
                consensus_w = np.zeros(d_features, dtype=np.float64)
                consensus_b = 0.0

                for nbr in topology.get(nid, []):
                    edge = (min(nid, nbr), max(nid, nbr))
                    sign = 1.0 if nid < nbr else -1.0
                    coupling_w += sign * lambda_weights[edge]
                    coupling_b += sign * lambda_bias[edge]
                    consensus_w += penalty_beta * (w_nodes[nid] - w_nodes[nbr])
                    consensus_b += penalty_beta * (b_nodes[nid] - b_nodes[nbr])

                total_grad_w = grad_w + coupling_w + consensus_w
                total_grad_b = grad_b + coupling_b + consensus_b

                # Perturbation on PRIMAL update every inner step (causes norm explosion in DP-ADMM)
                noise_w = (
                    np.random.normal(0.0, sigma, size=d_features)
                    if sigma > 0.0
                    else np.zeros(d_features)
                )
                noise_b = (
                    float(np.random.normal(0.0, sigma)) if sigma > 0.0 else 0.0
                )

                new_w_nodes[nid] = (
                    w_nodes[nid] - lr * total_grad_w + noise_w
                )
                new_b_nodes[nid] = (
                    b_nodes[nid] - lr * total_grad_b + noise_b
                )

            w_nodes = new_w_nodes
            b_nodes = new_b_nodes

        # Dual update without denoising shrinkage
        total_dual_sq = 0.0
        for edge in edges:
            u, v = edge
            diff_w = w_nodes[u] - w_nodes[v]
            diff_b = b_nodes[u] - b_nodes[v]
            lambda_weights[edge] += dual_lr_gamma * diff_w
            lambda_bias[edge] += dual_lr_gamma * diff_b
            total_dual_sq += np.sum(lambda_weights[edge] ** 2) + (
                lambda_bias[edge] ** 2
            )

        dual_norm = float(np.sqrt(total_dual_sq))
        primal_norms = [
            float(np.sqrt(np.sum(w**2) + b**2))
            for w, b in zip(w_nodes.values(), b_nodes.values())
        ]
        avg_primal_norm = float(np.mean(primal_norms))

        w_global = np.mean(list(w_nodes.values()), axis=0)
        b_global = float(np.mean(list(b_nodes.values())))
        probs_test = predict_proba(w_global, b_global, X_test)
        preds_test = (probs_test >= 0.5).astype(np.int32)
        test_acc = float(np.mean(preds_test == y_test))

        entry = {
            "round": round_num,
            "dual_norm": round(dual_norm, 5),
            "primal_norm": round(avg_primal_norm, 5),
            "alpha_value": 0.0,
            "test_accuracy": round(test_acc, 5),
        }
        round_history.append(entry)

        if log_round_callback and run_id is not None:
            log_round_callback(
                run_id=run_id,
                round_number=round_num,
                hospital_id=None,
                dual_norm=entry["dual_norm"],
                primal_norm=entry["primal_norm"],
                alpha_value=0.0,
                test_accuracy=entry["test_accuracy"],
            )

    w_final = np.mean(list(w_nodes.values()), axis=0)
    b_final = float(np.mean(list(b_nodes.values())))

    return {
        "w": w_final,
        "b": b_final,
        "round_history": round_history,
        "requires_central_server": False,
    }
