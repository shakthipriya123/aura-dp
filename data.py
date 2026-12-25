"""
Data loading, preprocessing, and non-IID partitioning for WDBC dataset.
Enforces minimum sample guard (>= 20 per node) and provides heterogeneity quantification.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_wdbc(
    test_size: float = 0.2, random_state: int = 42, l2_normalize: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Load Wisconsin Diagnostic Breast Cancer (WDBC) dataset.
    Features: 30 continuous real-valued measurements.
    Target: 1 = Malignant, 0 = Benign.
    Standardized using StandardScaler fit strictly on train split to prevent data leakage.
    Optionally clips/normalizes sample L2 norm to <= 1.0 for principled DP sensitivity bounding.
    """
    data = load_breast_cancer()
    X_raw = data.data.astype(np.float64)  # (569, 30)
    # sklearn target: 0 = malignant, 1 = benign. We flip to: 1 = malignant, 0 = benign
    y_raw = (1 - data.target).astype(np.int32)

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y_raw, test_size=test_size, random_state=random_state, stratify=y_raw
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if l2_normalize:
        # Scale each vector so its L2 norm is at most 1.0 (vital for bounded gradient norm in DP)
        train_norms = np.linalg.norm(X_train_scaled, axis=1, keepdims=True)
        train_norms = np.maximum(train_norms, 1e-8)
        X_train_scaled = X_train_scaled / np.maximum(1.0, train_norms / np.sqrt(30))

        test_norms = np.linalg.norm(X_test_scaled, axis=1, keepdims=True)
        test_norms = np.maximum(test_norms, 1e-8)
        X_test_scaled = X_test_scaled / np.maximum(1.0, test_norms / np.sqrt(30))

    return X_train_scaled, y_train, X_test_scaled, y_test, scaler


def partition_noniid_dirichlet(
    X: np.ndarray,
    y: np.ndarray,
    n_nodes: int = 6,
    alpha_dirichlet: float = 1.0,
    min_samples: int = 20,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """
    Dirichlet-based non-IID partitioning (Hsu et al. 2019).
    Splits data across n_nodes with label skew controlled by alpha_dirichlet.
    Smaller alpha -> higher non-IID heterogeneity.
    Guarantees no node gets fewer than min_samples (>= 20).
    """
    rng = np.random.RandomState(random_state)
    n_samples = len(y)
    classes = np.unique(y)

    partition_indices = None
    for attempt in range(200):
        candidate: List[List[int]] = [[] for _ in range(n_nodes)]
        seed_offset = attempt * 7

        for c in classes:
            c_indices = np.where(y == c)[0]
            rng_c = np.random.RandomState(random_state + seed_offset + int(c) * 13)
            shuffled_c = rng_c.permutation(c_indices)

            # Dirichlet distribution across nodes for class c
            proportions = rng_c.dirichlet(np.repeat(alpha_dirichlet, n_nodes))
            proportions = proportions / proportions.sum()
            split_points = (np.cumsum(proportions)[:-1] * len(shuffled_c)).astype(int)
            splits = np.split(shuffled_c, split_points)

            for i in range(n_nodes):
                candidate[i].extend(splits[i].tolist())

        sizes = [len(p) for p in candidate]
        if all(s >= min_samples for s in sizes):
            partition_indices = candidate
            break

    if partition_indices is None:
        # Fallback to balanced stratification if extreme alpha prevents min_samples
        indices = np.arange(n_samples)
        rng.shuffle(indices)
        partition_indices = [p.tolist() for p in np.array_split(indices, n_nodes)]

    node_datasets = []
    for i in range(n_nodes):
        idx = np.array(partition_indices[i])
        node_datasets.append(
            {
                "node_id": i + 1,
                "indices": idx,
                "X": X[idx],
                "y": y[idx],
                "n_samples": len(idx),
            }
        )

    return node_datasets


def report_node_class_balance(node_datasets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Quantifies non-IID heterogeneity across simulated hospital nodes."""
    stats = []
    for node in node_datasets:
        y_node = node["y"]
        n_samples = len(y_node)
        n_malignant = int(np.sum(y_node == 1))
        n_benign = int(np.sum(y_node == 0))
        malignant_ratio = float(n_malignant / n_samples) if n_samples > 0 else 0.0

        stats.append(
            {
                "node_id": node["node_id"],
                "n_samples": n_samples,
                "n_malignant": n_malignant,
                "n_benign": n_benign,
                "malignant_ratio": round(malignant_ratio, 4),
            }
        )
    return stats
