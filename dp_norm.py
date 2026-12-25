"""
Core DP-Norm decentralized federated learning algorithm (Fukami et al. 2024).
Implements ring topology message passing without a central server.
Includes the novel contribution: Proportional Controller Adaptive-Alpha for dynamic dual denoising.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from model import gradient, loss, predict_proba
from privacy import sigma_dp_norm


def ring_neighbors(node_ids: List[int]) -> Dict[int, List[int]]:
    """
    Constructs a peer-to-peer ring graph topology among currently active nodes.
    Each node i is connected to its predecessor and successor in the ring.
    Node-dropout: if a hospital is offline, the ring dynamically bypasses it.
    """
    n = len(node_ids)
    if n <= 1:
        return {node_ids[0]: []} if n == 1 else {}

    neighbors: Dict[int, List[int]] = {}
    for idx, node in enumerate(node_ids):
        left = node_ids[(idx - 1) % n]
        right = node_ids[(idx + 1) % n]
        # Avoid duplicate neighbor if only 2 nodes
        neighbors[node] = [left] if left == right else [left, right]
    return neighbors


def train_dp_norm(
    node_datasets: List[Dict[str, Any]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_rounds: int = 50,
    inner_steps: int = 3,
    epsilon: Optional[float] = 1.9,
    delta: float = 1e-5,
    adaptive_alpha: bool = True,
    init_alpha: float = 0.1,
    target_norm: float = 1.0,
    alpha_min: float = 0.01,
    alpha_max: float = 0.95,
    lr: float = 0.05,
    penalty_beta: float = 0.1,
    dual_lr_gamma: float = 0.1,
    log_round_callback: Optional[Callable[..., None]] = None,
    run_id: Optional[int] = None,
    active_node_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Algorithm 1: DP-Norm (Fukami et al. 2024) + Adaptive Alpha Proportional Controller.
    Decentralized ring communication (peer-to-peer, no central coordinator).
    Noise injected into dual variable ONCE per outer round.
    Dual denoising term: rho(lambda) = (alpha / 2) * ||lambda||^2.
    """
    # Filter active nodes (node-dropout robustness)
    if active_node_ids is not None:
        active_nodes = [d for d in node_datasets if d["node_id"] in active_node_ids]
    else:
        active_nodes = node_datasets

    if not active_nodes:
        raise ValueError("Cannot train with 0 active nodes.")

    active_ids = [d["node_id"] for d in active_nodes]
    topology = ring_neighbors(active_ids)

    d_features = active_nodes[0]["X"].shape[1]
    w_nodes = {node_id: np.zeros(d_features, dtype=np.float64) for node_id in active_ids}
    b_nodes = {node_id: 0.0 for node_id in active_ids}

    # Directed edges for ring: each unique undirected edge has dual variables
    # For edge (i, j) with i < j, A_{i|j} = +1 and A_{j|i} = -1
    edges: List[Tuple[int, int]] = []
    seen = set()
    for u in active_ids:
        for v in topology.get(u, []):
            edge = (min(u, v), max(u, v))
            if edge not in seen:
                seen.add(edge)
                edges.append(edge)

    # Dual variables on edges: lambda_e of shape (d_features,)
    lambda_weights = {edge: np.zeros(d_features, dtype=np.float64) for edge in edges}
    lambda_bias = {edge: 0.0 for edge in edges}

    sigma = sigma_dp_norm(epsilon, delta=delta, sensitivity=1.0)
    current_alpha = init_alpha

    round_history = []

    for round_num in range(1, n_rounds + 1):
        # 1. Dual Perturbation (ONCE per outer round in DP-Norm)
        if sigma > 0.0:
            for edge in edges:
                noise_w = np.random.normal(0.0, sigma, size=d_features)
                noise_b = float(np.random.normal(0.0, sigma))
                lambda_weights[edge] += noise_w
                lambda_bias[edge] += noise_b

        # 2. Inner Iterations (Local Primal Updates + Ring Message Passing)
        for k in range(inner_steps):
            new_w_nodes = {}
            new_b_nodes = {}

            for node in active_nodes:
                nid = node["node_id"]
                X_local = node["X"]
                y_local = node["y"]

                grad_w, grad_b = gradient(w_nodes[nid], b_nodes[nid], X_local, y_local)

                # Coupling with neighbors along ring edges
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

                new_w_nodes[nid] = w_nodes[nid] - lr * total_grad_w
                new_b_nodes[nid] = b_nodes[nid] - lr * total_grad_b

            w_nodes = new_w_nodes
            b_nodes = new_b_nodes

        # 3. Dual Variable Update with Denoising Term rho(lambda) = (alpha/2)*||lambda||^2
        total_dual_sq = 0.0
        for edge in edges:
            u, v = edge
            diff_w = w_nodes[u] - w_nodes[v]
            diff_b = b_nodes[u] - b_nodes[v]

            # Denoising shrinkage: (1.0 - current_alpha) + gradient of consensus
            lambda_weights[edge] = (
                (1.0 - current_alpha) * lambda_weights[edge] + dual_lr_gamma * diff_w
            )
            lambda_bias[edge] = (
                (1.0 - current_alpha) * lambda_bias[edge] + dual_lr_gamma * diff_b
            )
            total_dual_sq += np.sum(lambda_weights[edge] ** 2) + (lambda_bias[edge] ** 2)

        dual_norm = float(np.sqrt(total_dual_sq))

        # 4. Primal Norm (Average Model Norm across nodes)
        primal_norms = [float(np.sqrt(np.sum(w**2) + b**2)) for w, b in zip(w_nodes.values(), b_nodes.values())]
        avg_primal_norm = float(np.mean(primal_norms))

        # 5. NOVEL CONTRIBUTION: Adaptive Alpha Proportional Controller
        # Removes manual alpha hyperparameter search by dynamically dampening norm explosion
        if adaptive_alpha and target_norm > 0:
            ratio = dual_norm / target_norm
            current_alpha = float(np.clip(current_alpha * ratio, alpha_min, alpha_max))

        # 6. Global Model Consensus Evaluation on Test Cohort
        w_global = np.mean(list(w_nodes.values()), axis=0)
        b_global = float(np.mean(list(b_nodes.values())))
        probs_test = predict_proba(w_global, b_global, X_test)
        preds_test = (probs_test >= 0.5).astype(np.int32)
        test_acc = float(np.mean(preds_test == y_test))

        round_entry = {
            "round": round_num,
            "dual_norm": round(dual_norm, 5),
            "primal_norm": round(avg_primal_norm, 5),
            "alpha_value": round(current_alpha, 5),
            "test_accuracy": round(test_acc, 5),
        }
        round_history.append(round_entry)

        if log_round_callback and run_id is not None:
            log_round_callback(
                run_id=run_id,
                round_number=round_num,
                hospital_id=None,
                dual_norm=round_entry["dual_norm"],
                primal_norm=round_entry["primal_norm"],
                alpha_value=round_entry["alpha_value"],
                test_accuracy=round_entry["test_accuracy"],
            )

    w_final = np.mean(list(w_nodes.values()), axis=0)
    b_final = float(np.mean(list(b_nodes.values())))

    return {
        "w": w_final,
        "b": b_final,
        "round_history": round_history,
        "final_alpha": current_alpha,
        "w_nodes": w_nodes,
        "b_nodes": b_nodes,
    }
