"""
Database management module for Adaptive DP-Norm: Privacy-Aware Breast Cancer Detection.
Implements standard ANSI SQL types compatible with SQLite and easy migration to PostgreSQL.
Patient data is strictly scoped by hospital_id to enforce real-world federated boundaries.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.datasets import load_breast_cancer

DB_FILE = Path(__file__).parent / "breast_cancer_dp.db"


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = db_path or str(DB_FILE)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Create all relational tables and indexes if they do not exist."""
    conn = get_connection(db_path)
    with conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS hospitals (
            hospital_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            n_samples INTEGER NOT NULL,
            malignant_ratio REAL NOT NULL,
            is_online BOOLEAN DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS patients (
            patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
            hospital_id INTEGER NOT NULL REFERENCES hospitals(hospital_id),
            features TEXT NOT NULL,
            true_label INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS training_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            method TEXT NOT NULL,
            epsilon REAL,
            delta REAL,
            n_nodes INTEGER,
            n_rounds INTEGER,
            alpha_dirichlet REAL,
            started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            finished_at TIMESTAMP,
            status TEXT DEFAULT 'pending',
            final_accuracy REAL,
            final_precision REAL,
            final_recall REAL,
            final_f1 REAL,
            final_auc REAL,
            noise_injection_freq TEXT
        );

        CREATE TABLE IF NOT EXISTS round_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL REFERENCES training_runs(run_id),
            round_number INTEGER NOT NULL,
            hospital_id INTEGER REFERENCES hospitals(hospital_id),
            dual_norm REAL,
            primal_norm REAL,
            alpha_value REAL,
            test_accuracy REAL
        );

        CREATE TABLE IF NOT EXISTS model_weights (
            weight_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL REFERENCES training_runs(run_id),
            weights TEXT NOT NULL,
            scaler_mean TEXT NOT NULL,
            scaler_scale TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS predictions (
            prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL REFERENCES training_runs(run_id),
            patient_id INTEGER REFERENCES patients(patient_id),
            input_features TEXT NOT NULL,
            predicted_probability REAL NOT NULL,
            predicted_label INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS mia_results (
            mia_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL REFERENCES training_runs(run_id),
            attack_auc REAL NOT NULL,
            seed INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_patients_hospital ON patients(hospital_id);
        CREATE INDEX IF NOT EXISTS idx_round_logs_run ON round_logs(run_id, round_number);
        CREATE INDEX IF NOT EXISTS idx_predictions_run ON predictions(run_id);
        CREATE INDEX IF NOT EXISTS idx_mia_run ON mia_results(run_id);
        """)
    conn.close()


# ====================================================================
# HOSPITAL OPERATIONS
# ====================================================================

def insert_hospital(
    hospital_id: int,
    name: str,
    n_samples: int,
    malignant_ratio: float,
    is_online: bool = True,
    db_path: Optional[str] = None,
) -> None:
    conn = get_connection(db_path)
    with conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO hospitals (hospital_id, name, n_samples, malignant_ratio, is_online)
            VALUES (?, ?, ?, ?, ?);
            """,
            (hospital_id, name, n_samples, malignant_ratio, 1 if is_online else 0),
        )
    conn.close()


def get_hospitals(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT hospital_id, name, n_samples, malignant_ratio, is_online, created_at FROM hospitals ORDER BY hospital_id;"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_hospital_by_id(hospital_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    row = conn.execute(
        "SELECT hospital_id, name, n_samples, malignant_ratio, is_online, created_at FROM hospitals WHERE hospital_id = ?;",
        (hospital_id,),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def toggle_hospital_online(hospital_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    with conn:
        cur = conn.execute(
            "SELECT is_online FROM hospitals WHERE hospital_id = ?;", (hospital_id,)
        )
        row = cur.fetchone()
        if not row:
            conn.close()
            return None
        new_status = 0 if row["is_online"] else 1
        conn.execute(
            "UPDATE hospitals SET is_online = ? WHERE hospital_id = ?;",
            (new_status, hospital_id),
        )
    conn.close()
    return get_hospital_by_id(hospital_id, db_path)


# ====================================================================
# PATIENT OPERATIONS (Strict Hospital Scoping)
# ====================================================================

def insert_patient(
    hospital_id: int,
    features: List[float],
    true_label: Optional[int],
    db_path: Optional[str] = None,
) -> int:
    conn = get_connection(db_path)
    with conn:
        cur = conn.execute(
            """
            INSERT INTO patients (hospital_id, features, true_label)
            VALUES (?, ?, ?);
            """,
            (hospital_id, json.dumps(features), true_label),
        )
        patient_id = cur.lastrowid
    conn.close()
    return patient_id


def get_patients_by_hospital(
    hospital_id: int, limit: int = 200, db_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Logical privacy boundary: Patient data strictly scoped to hospital_id."""
    conn = get_connection(db_path)
    rows = conn.execute(
        """
        SELECT patient_id, hospital_id, features, true_label, created_at
        FROM patients
        WHERE hospital_id = ?
        ORDER BY patient_id
        LIMIT ?;
        """,
        (hospital_id, limit),
    ).fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        d["features"] = json.loads(d["features"])
        result.append(d)
    return result


def get_patient_by_id(patient_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    row = conn.execute(
        """
        SELECT patient_id, hospital_id, features, true_label, created_at
        FROM patients
        WHERE patient_id = ?;
        """,
        (patient_id,),
    ).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    d["features"] = json.loads(d["features"])
    return d


# ====================================================================
# TRAINING RUN OPERATIONS
# ====================================================================

def create_training_run(
    method: str,
    epsilon: Optional[float],
    delta: Optional[float] = 1e-5,
    n_nodes: int = 6,
    n_rounds: int = 50,
    alpha_dirichlet: float = 1.0,
    noise_injection_freq: str = "once/round",
    db_path: Optional[str] = None,
) -> int:
    conn = get_connection(db_path)
    with conn:
        cur = conn.execute(
            """
            INSERT INTO training_runs (
                method, epsilon, delta, n_nodes, n_rounds, alpha_dirichlet,
                status, noise_injection_freq
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?);
            """,
            (method, epsilon, delta, n_nodes, n_rounds, alpha_dirichlet, noise_injection_freq),
        )
        run_id = cur.lastrowid
    conn.close()
    return run_id


def update_training_run_status(
    run_id: int,
    status: str,
    metrics: Optional[Dict[str, float]] = None,
    db_path: Optional[str] = None,
) -> None:
    conn = get_connection(db_path)
    with conn:
        if status in ("completed", "failed"):
            if metrics:
                conn.execute(
                    """
                    UPDATE training_runs
                    SET status = ?,
                        finished_at = CURRENT_TIMESTAMP,
                        final_accuracy = ?,
                        final_precision = ?,
                        final_recall = ?,
                        final_f1 = ?,
                        final_auc = ?
                    WHERE run_id = ?;
                    """,
                    (
                        status,
                        metrics.get("accuracy"),
                        metrics.get("precision"),
                        metrics.get("recall"),
                        metrics.get("f1"),
                        metrics.get("auc"),
                        run_id,
                    ),
                )
            else:
                conn.execute(
                    "UPDATE training_runs SET status = ?, finished_at = CURRENT_TIMESTAMP WHERE run_id = ?;",
                    (status, run_id),
                )
        else:
            conn.execute(
                "UPDATE training_runs SET status = ? WHERE run_id = ?;",
                (status, run_id),
            )
    conn.close()


def get_training_run(run_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    row = conn.execute(
        """
        SELECT run_id, method, epsilon, delta, n_nodes, n_rounds, alpha_dirichlet,
               started_at, finished_at, status, final_accuracy, final_precision,
               final_recall, final_f1, final_auc, noise_injection_freq
        FROM training_runs
        WHERE run_id = ?;
        """,
        (run_id,),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def list_training_runs(
    method: Optional[str] = None,
    status: Optional[str] = None,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    query = "SELECT * FROM training_runs WHERE 1=1"
    params: List[Any] = []
    if method:
        query += " AND method = ?"
        params.append(method)
    if status:
        query += " AND status = ?"
        params.append(status)
    query += " ORDER BY run_id DESC;"
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ====================================================================
# ROUND LOG OPERATIONS (Norm stability & trajectory audit trail)
# ====================================================================

def log_round(
    run_id: int,
    round_number: int,
    hospital_id: Optional[int],
    dual_norm: Optional[float],
    primal_norm: Optional[float],
    alpha_value: Optional[float],
    test_accuracy: Optional[float],
    db_path: Optional[str] = None,
) -> None:
    conn = get_connection(db_path)
    with conn:
        conn.execute(
            """
            INSERT INTO round_logs (
                run_id, round_number, hospital_id, dual_norm, primal_norm, alpha_value, test_accuracy
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (run_id, round_number, hospital_id, dual_norm, primal_norm, alpha_value, test_accuracy),
        )
    conn.close()


def get_round_logs(run_id: int, hospital_id: Optional[int] = None, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    if hospital_id is not None:
        rows = conn.execute(
            """
            SELECT log_id, run_id, round_number, hospital_id, dual_norm, primal_norm, alpha_value, test_accuracy
            FROM round_logs
            WHERE run_id = ? AND hospital_id = ?
            ORDER BY round_number ASC;
            """,
            (run_id, hospital_id),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT log_id, run_id, round_number, hospital_id, dual_norm, primal_norm, alpha_value, test_accuracy
            FROM round_logs
            WHERE run_id = ? AND hospital_id IS NULL
            ORDER BY round_number ASC;
            """,
            (run_id,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ====================================================================
# MODEL WEIGHTS & SCALER
# ====================================================================

def save_model_weights(
    run_id: int,
    weights: List[float],
    scaler_mean: List[float],
    scaler_scale: List[float],
    db_path: Optional[str] = None,
) -> None:
    conn = get_connection(db_path)
    with conn:
        conn.execute(
            """
            INSERT INTO model_weights (run_id, weights, scaler_mean, scaler_scale)
            VALUES (?, ?, ?, ?);
            """,
            (
                run_id,
                json.dumps(weights),
                json.dumps(scaler_mean),
                json.dumps(scaler_scale),
            ),
        )
    conn.close()


def get_model_weights(run_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    row = conn.execute(
        """
        SELECT weight_id, run_id, weights, scaler_mean, scaler_scale
        FROM model_weights
        WHERE run_id = ?
        ORDER BY weight_id DESC
        LIMIT 1;
        """,
        (run_id,),
    ).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    d["weights"] = json.loads(d["weights"])
    d["scaler_mean"] = json.loads(d["scaler_mean"])
    d["scaler_scale"] = json.loads(d["scaler_scale"])
    return d


# ====================================================================
# PREDICTION AUDIT TRAIL
# ====================================================================

def log_prediction(
    run_id: int,
    input_features: List[float],
    predicted_probability: float,
    predicted_label: int,
    patient_id: Optional[int] = None,
    db_path: Optional[str] = None,
) -> int:
    conn = get_connection(db_path)
    with conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                run_id, patient_id, input_features, predicted_probability, predicted_label
            ) VALUES (?, ?, ?, ?, ?);
            """,
            (
                run_id,
                patient_id,
                json.dumps(input_features),
                predicted_probability,
                predicted_label,
            ),
        )
        prediction_id = cur.lastrowid
    conn.close()
    return prediction_id


def get_predictions(run_id: Optional[int] = None, limit: int = 50, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    if run_id:
        rows = conn.execute(
            """
            SELECT prediction_id, run_id, patient_id, input_features, predicted_probability, predicted_label, created_at
            FROM predictions
            WHERE run_id = ?
            ORDER BY prediction_id DESC
            LIMIT ?;
            """,
            (run_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT prediction_id, run_id, patient_id, input_features, predicted_probability, predicted_label, created_at
            FROM predictions
            ORDER BY prediction_id DESC
            LIMIT ?;
            """,
            (limit,),
        ).fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        d["input_features"] = json.loads(d["input_features"])
        result.append(d)
    return result


# ====================================================================
# MIA RESULTS (Empirical Privacy Validation)
# ====================================================================

def log_mia_result(
    run_id: int,
    attack_auc: float,
    seed: Optional[int] = None,
    db_path: Optional[str] = None,
) -> None:
    conn = get_connection(db_path)
    with conn:
        conn.execute(
            """
            INSERT INTO mia_results (run_id, attack_auc, seed)
            VALUES (?, ?, ?);
            """,
            (run_id, attack_auc, seed),
        )
    conn.close()


def get_mia_results(run_id: Optional[int] = None, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    if run_id:
        rows = conn.execute(
            """
            SELECT mia_id, run_id, attack_auc, seed, created_at
            FROM mia_results
            WHERE run_id = ?
            ORDER BY mia_id ASC;
            """,
            (run_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT mia_id, run_id, attack_auc, seed, created_at
            FROM mia_results
            ORDER BY mia_id ASC;
            """
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ====================================================================
# AGGREGATED COMPARISON HELPER (FOR DASHBOARD)
# ====================================================================

def get_comparison_summary(db_path: Optional[str] = None) -> Dict[str, Any]:
    conn = get_connection(db_path)
    runs = conn.execute(
        """
        SELECT r.run_id, r.method, r.epsilon, r.delta, r.n_nodes, r.n_rounds, r.alpha_dirichlet,
               r.final_accuracy, r.final_precision, r.final_recall, r.final_f1, r.final_auc,
               r.noise_injection_freq,
               AVG(m.attack_auc) as avg_mia_auc
        FROM training_runs r
        LEFT JOIN mia_results m ON r.run_id = m.run_id
        WHERE r.status = 'completed'
        GROUP BY r.run_id
        ORDER BY r.method, r.epsilon ASC;
        """
    ).fetchall()
    conn.close()

    runs_list = [dict(r) for r in runs]
    return {
        "runs": runs_list,
        "count": len(runs_list),
    }


# ====================================================================
# SEED DATABASE ON FIRST RUN
# ====================================================================

HOSPITAL_NAMES = [
    "Metro Health Oncology",
    "St. Jude Regional Breast Center",
    "City Cancer Institute",
    "University Medical Care",
    "Riverside Diagnostic Clinic",
    "Highland Memorial Hospital",
]


def seed_hospitals_and_patients(db_path: Optional[str] = None, alpha_dirichlet: float = 1.0) -> None:
    """
    Seed 6 hospitals with Dirichlet non-IID partition of WDBC.
    Ensures that every node receives at least 20 samples.
    """
    conn = get_connection(db_path)
    existing_hospitals = conn.execute("SELECT COUNT(*) as count FROM hospitals;").fetchone()["count"]
    if existing_hospitals >= 6:
        conn.close()
        return

    data = load_breast_cancer()
    X = data.data  # shape (569, 30)
    y = data.target  # 0 = malignant, 1 = benign in sklearn; let's map: 1 = malignant, 0 = benign
    y = 1 - y

    n_nodes = 6
    min_samples_per_node = 20

    # Non-IID Dirichlet partitioning (Hsu et al. 2019)
    rng = np.random.RandomState(42)
    max_attempts = 100
    partition_indices = None

    for _ in range(max_attempts):
        candidate_partitions: List[List[int]] = [[] for _ in range(n_nodes)]
        for c in [0, 1]:
            c_indices = np.where(y == c)[0]
            rng.shuffle(c_indices)
            proportions = rng.dirichlet(np.repeat(alpha_dirichlet, n_nodes))
            proportions = proportions / proportions.sum()
            split_points = (np.cumsum(proportions)[:-1] * len(c_indices)).astype(int)
            splits = np.split(c_indices, split_points)
            for i in range(n_nodes):
                candidate_partitions[i].extend(splits[i].tolist())

        sizes = [len(p) for p in candidate_partitions]
        if all(s >= min_samples_per_node for s in sizes):
            partition_indices = candidate_partitions
            break

    if partition_indices is None:
        indices = np.arange(len(y))
        rng.shuffle(indices)
        partition_indices = [p.tolist() for p in np.array_split(indices, n_nodes)]

    for i in range(n_nodes):
        node_patient_indices = partition_indices[i]
        node_y = y[node_patient_indices]
        n_samples = len(node_patient_indices)
        malignant_ratio = float(np.mean(node_y))
        h_id = i + 1
        name = HOSPITAL_NAMES[i]

        insert_hospital(
            hospital_id=h_id,
            name=name,
            n_samples=n_samples,
            malignant_ratio=malignant_ratio,
            is_online=True,
            db_path=db_path,
        )

        for p_idx in node_patient_indices:
            feat = X[p_idx].tolist()
            lbl = int(y[p_idx])
            insert_patient(
                hospital_id=h_id,
                features=feat,
                true_label=lbl,
                db_path=db_path,
            )

    conn.close()


if __name__ == "__main__":
    init_db()
    seed_hospitals_and_patients()
    print("Database initialized and seeded successfully.")
