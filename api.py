"""
FastAPI REST API for Adaptive DP-Norm: Privacy-Aware Breast Cancer Detection.
Provides endpoints for hospital network status, federated training runs,
norm & audit logs, clinical prediction inference, MIA privacy sweeps, and comparative benchmarks.
"""

from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
import numpy as np

import db
from baselines import (
    train_centralized,
    train_dp_admm,
    train_fedavg_dp,
    train_single_node,
)
from data import (
    load_wdbc,
    partition_noniid_dirichlet,
    report_node_class_balance,
)
from dp_norm import train_dp_norm
from evaluate import compute_metrics
from mia import run_mia_sweep
from model import predict_proba
from pathway import generate_care_pathway
from privacy import get_privacy_metadata

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"

# Ensure database and seeds exist
db.init_db()
db.seed_hospitals_and_patients()
try:
    import portal_db
    portal_db.seed_portal_data()
except Exception as e:
    print(f"Warning: portal_db seed failed: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    db.seed_hospitals_and_patients()
    try:
        import portal_db
        portal_db.seed_portal_data()
    except Exception as e:
        print(f"Warning: portal_db seed in lifespan failed: {e}")
    yield


app = FastAPI(
    title="Adaptive DP-Norm: Privacy-Aware Breast Cancer Detection API",
    description="Decentralized Differential Privacy Federated Learning System",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ====================================================================
# PYDANTIC SCHEMAS
# ====================================================================

class TrainingRunCreate(BaseModel):
    method: str = Field(
        ...,
        description="Training method: 'dp_norm_adaptive' | 'dp_norm_fixed' | 'fedavg_dp' | 'dp_admm' | 'centralized'",
    )
    epsilon: Optional[float] = Field(
        1.9,
        description="Privacy budget epsilon. Set null or <=0 for infinite/non-private.",
    )
    n_rounds: int = Field(30, ge=5, le=200, description="Number of communication rounds")
    alpha_dirichlet: float = Field(
        1.0, ge=0.1, le=10.0, description="Dirichlet non-IID partition severity"
    )

    @field_validator("method")
    @classmethod
    def validate_method(cls, v: str) -> str:
        valid = {
            "dp_norm_adaptive",
            "dp_norm_fixed",
            "fedavg_dp",
            "dp_admm",
            "centralized",
        }
        if v not in valid:
            raise ValueError(f"Method must be one of {valid}")
        return v


class PredictionRequest(BaseModel):
    features: Optional[List[float]] = Field(
        None, description="Array of 30 WDBC continuous features"
    )
    patient_id: Optional[int] = Field(
        None, description="Optional ID of existing patient record in database"
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: Optional[List[float]]) -> Optional[List[float]]:
        if v is not None and len(v) != 30:
            raise ValueError(f"Feature vector must contain exactly 30 values (got {len(v)})")
        return v


# ====================================================================
# BACKGROUND TRAINING WORKER
# ====================================================================

def run_training_worker(
    run_id: int,
    method: str,
    epsilon: Optional[float],
    n_rounds: int,
    alpha_dirichlet: float,
    db_path: Optional[str] = None,
) -> None:
    """Executes model training asynchronously in background and updates DB."""
    try:
        db.update_training_run_status(run_id, status="running", db_path=db_path)

        # 1. Get active (online) hospitals for node-dropout robustness
        hospitals = db.get_hospitals(db_path)
        active_hids = [h["hospital_id"] for h in hospitals if h["is_online"]]
        if not active_hids:
            raise ValueError("No active/online hospitals available for training.")

        # 2. Load dataset and partition
        X_train, y_train, X_test, y_test, scaler = load_wdbc(
            test_size=0.2, random_state=42, l2_normalize=True
        )
        node_datasets = partition_noniid_dirichlet(
            X_train,
            y_train,
            n_nodes=len(hospitals),
            alpha_dirichlet=alpha_dirichlet,
            min_samples=20,
            random_state=42,
        )

        def log_cb(run_id, round_number, hospital_id, dual_norm, primal_norm, alpha_value, test_accuracy):
            db.log_round(
                run_id=run_id,
                round_number=round_number,
                hospital_id=hospital_id,
                dual_norm=dual_norm,
                primal_norm=primal_norm,
                alpha_value=alpha_value,
                test_accuracy=test_accuracy,
                db_path=db_path,
            )

        # 3. Execute appropriate training algorithm
        if method == "dp_norm_adaptive":
            train_res = train_dp_norm(
                node_datasets=node_datasets,
                X_test=X_test,
                y_test=y_test,
                n_rounds=n_rounds,
                inner_steps=3,
                epsilon=epsilon,
                adaptive_alpha=True,
                log_round_callback=log_cb,
                run_id=run_id,
                active_node_ids=active_hids,
            )
        elif method == "dp_norm_fixed":
            train_res = train_dp_norm(
                node_datasets=node_datasets,
                X_test=X_test,
                y_test=y_test,
                n_rounds=n_rounds,
                inner_steps=3,
                epsilon=epsilon,
                adaptive_alpha=False,
                init_alpha=0.1,
                log_round_callback=log_cb,
                run_id=run_id,
                active_node_ids=active_hids,
            )
        elif method == "fedavg_dp":
            train_res = train_fedavg_dp(
                node_datasets=node_datasets,
                X_test=X_test,
                y_test=y_test,
                n_rounds=n_rounds,
                inner_steps=3,
                epsilon=epsilon,
                log_round_callback=log_cb,
                run_id=run_id,
                active_node_ids=active_hids,
            )
        elif method == "dp_admm":
            train_res = train_dp_admm(
                node_datasets=node_datasets,
                X_test=X_test,
                y_test=y_test,
                n_rounds=n_rounds,
                inner_steps=3,
                epsilon=epsilon,
                log_round_callback=log_cb,
                run_id=run_id,
                active_node_ids=active_hids,
            )
        elif method == "centralized":
            train_res = train_centralized(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                n_rounds=n_rounds,
                log_round_callback=log_cb,
                run_id=run_id,
            )
        else:
            raise ValueError(f"Unsupported method: {method}")

        w = train_res["w"]
        b = train_res["b"]

        # 4. Save Model Weights & Scaler
        scaler_mean = scaler.mean_.tolist()
        scaler_scale = scaler.scale_.tolist()
        # Combine weights and bias: last element is bias
        weights_with_bias = np.append(w, b).tolist()
        db.save_model_weights(
            run_id=run_id,
            weights=weights_with_bias,
            scaler_mean=scaler_mean,
            scaler_scale=scaler_scale,
            db_path=db_path,
        )

        # 5. Evaluate final metrics on test cohort
        probs_test = predict_proba(w, b, X_test)
        metrics = compute_metrics(y_test, probs_test)

        # 6. Run baseline MIA evaluation across 5 seeds
        def log_mia_cb(run_id, attack_auc, seed):
            db.log_mia_result(run_id=run_id, attack_auc=attack_auc, seed=seed, db_path=db_path)

        run_mia_sweep(
            w=w,
            b=b,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            n_seeds=5,
            log_mia_callback=log_mia_cb,
            run_id=run_id,
        )

        # 7. Update status to completed
        db.update_training_run_status(
            run_id=run_id,
            status="completed",
            metrics={
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "auc": metrics["auc"],
            },
            db_path=db_path,
        )
    except Exception as e:
        print(f"Error in training run {run_id}: {e}")
        db.update_training_run_status(run_id, status="failed", db_path=db_path)


# ====================================================================
# API ENDPOINTS
# ====================================================================

@app.get("/hospitals", summary="List all hospitals and non-IID heterogeneity stats")
def get_hospitals():
    hospitals = db.get_hospitals()
    for h in hospitals:
        h["id"] = h["hospital_id"]
    return {"hospitals": hospitals, "total_nodes": len(hospitals)}


@app.get("/hospitals/{hospital_id}/patients", summary="Get patients logically scoped to a hospital")
def get_hospital_patients(hospital_id: int, limit: int = 150):
    hospital = db.get_hospital_by_id(hospital_id)
    if not hospital:
        raise HTTPException(status_code=404, detail="Hospital not found")
    patients = db.get_patients_by_hospital(hospital_id, limit=limit)
    return {
        "hospital": hospital,
        "patients": patients,
        "count": len(patients),
    }


@app.post("/hospitals/{hospital_id}/toggle-online", summary="Toggle hospital online/offline for dropout robustness")
def toggle_hospital(hospital_id: int):
    updated = db.toggle_hospital_online(hospital_id)
    if not updated:
        raise HTTPException(status_code=404, detail="Hospital not found")
    return {
        "hospital_id": hospital_id,
        "name": updated["name"],
        "is_online": bool(updated["is_online"]),
        "status_text": "Online (Participating in Ring)" if updated["is_online"] else "Offline (Bypassed by Ring)",
    }


@app.post("/training-runs", status_code=status.HTTP_201_CREATED, summary="Trigger a new federated training run")
def create_run(run_req: TrainingRunCreate, background_tasks: BackgroundTasks):
    meta = get_privacy_metadata(run_req.method, run_req.epsilon, steps=run_req.n_rounds * 3)

    run_id = db.create_training_run(
        method=run_req.method,
        epsilon=run_req.epsilon if meta["is_private"] else None,
        delta=1e-5 if meta["is_private"] else None,
        n_nodes=6,
        n_rounds=run_req.n_rounds,
        alpha_dirichlet=run_req.alpha_dirichlet,
        noise_injection_freq=meta["injection_frequency"],
    )

    background_tasks.add_task(
        run_training_worker,
        run_id=run_id,
        method=run_req.method,
        epsilon=run_req.epsilon if meta["is_private"] else None,
        n_rounds=run_req.n_rounds,
        alpha_dirichlet=run_req.alpha_dirichlet,
    )

    return {
        "run_id": run_id,
        "status": "pending",
        "method": run_req.method,
        "epsilon": run_req.epsilon,
        "privacy_metadata": meta,
        "message": f"Training run {run_id} queued successfully.",
    }


@app.get("/training-runs", summary="List all training runs with optional method and status filter")
def list_runs(
    method: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
):
    runs = db.list_training_runs(method=method, status=status)
    return {"runs": runs, "count": len(runs)}


@app.get("/training-runs/{run_id}", summary="Get training run details and metrics")
def get_run(run_id: int):
    run = db.get_training_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    meta = get_privacy_metadata(
        run["method"], run["epsilon"], steps=run["n_rounds"] * 3
    )
    return {"run": run, "privacy_metadata": meta}


@app.get("/training-runs/{run_id}/rounds", summary="Get full round audit logs for charts")
def get_rounds(run_id: int, hospital_id: Optional[int] = Query(None)):
    run = db.get_training_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    rounds = db.get_round_logs(run_id, hospital_id=hospital_id)
    return {
        "run_id": run_id,
        "method": run["method"],
        "epsilon": run["epsilon"],
        "rounds": rounds,
        "count": len(rounds),
    }


@app.post("/training-runs/{run_id}/predict", summary="Run clinical breast cancer inference")
def predict_endpoint(run_id: int, req: PredictionRequest):
    run = db.get_training_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    if run["status"] != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Cannot predict with run in status '{run['status']}'. Wait for completion.",
        )

    model_data = db.get_model_weights(run_id)
    if not model_data:
        raise HTTPException(status_code=404, detail="Model weights not found for this run")

    raw_features: Optional[List[float]] = None
    true_label: Optional[int] = None

    if req.patient_id is not None:
        patient = db.get_patient_by_id(req.patient_id)
        if not patient:
            raise HTTPException(status_code=404, detail="Patient record not found")
        raw_features = patient["features"]
        true_label = patient["true_label"]
    elif req.features is not None:
        raw_features = req.features
    else:
        raise HTTPException(
            status_code=400,
            detail="Either 'patient_id' or 'features' (30 values) must be provided.",
        )

    # Standardize input using saved scaler
    feat_arr = np.array(raw_features, dtype=np.float64)
    mean_arr = np.array(model_data["scaler_mean"], dtype=np.float64)
    scale_arr = np.array(model_data["scaler_scale"], dtype=np.float64)
    scaled_feat = (feat_arr - mean_arr) / np.maximum(scale_arr, 1e-8)

    # Scale vector L2 norm to match training
    norm_val = np.linalg.norm(scaled_feat)
    if norm_val > 0:
        scaled_feat = scaled_feat / np.maximum(1.0, norm_val / np.sqrt(30))

    # Separate weights and bias (bias is last element)
    weights_all = np.array(model_data["weights"], dtype=np.float64)
    w = weights_all[:-1]
    b = float(weights_all[-1])

    prob = float(predict_proba(w, b, scaled_feat[np.newaxis, :])[0])
    pred_label = 1 if prob >= 0.5 else 0

    # Risk level classification
    if prob >= 0.75:
        risk = "High Risk (Strong Malignancy Indicators)"
    elif prob >= 0.50:
        risk = "Moderate Risk (Malignancy Threshold Exceeded)"
    elif prob >= 0.25:
        risk = "Low-to-Moderate Risk (Predominantly Benign)"
    else:
        risk = "Low Risk (Typical Benign Profile)"

    # Audit logging
    pred_id = db.log_prediction(
        run_id=run_id,
        input_features=raw_features,
        predicted_probability=round(prob, 4),
        predicted_label=pred_label,
        patient_id=req.patient_id,
    )

    pred_class_str = "Malignant" if pred_label == 1 else "Benign"
    conf_score = prob if pred_label == 1 else (1.0 - prob)
    care_pathway = generate_care_pathway(
        risk_tier=risk,
        confidence=conf_score,
        predicted_class=pred_class_str,
    )

    return {
        "prediction_id": pred_id,
        "run_id": run_id,
        "patient_id": req.patient_id,
        "predicted_probability": round(prob, 4),
        "predicted_label": pred_label,
        "predicted_class": pred_class_str,
        "risk_level": risk,
        "true_label": true_label,
        "true_class": ("Malignant" if true_label == 1 else "Benign") if true_label is not None else None,
        "clinical_concordance": (pred_label == true_label) if true_label is not None else None,
        "care_pathway": care_pathway,
    }


@app.post("/training-runs/{run_id}/mia", summary="Trigger empirical Membership Inference Attack sweep")
def run_mia_endpoint(run_id: int, n_seeds: int = Query(5, ge=1, le=20)):
    run = db.get_training_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    if run["status"] != "completed":
        raise HTTPException(status_code=400, detail="Cannot run MIA on incomplete run")

    model_data = db.get_model_weights(run_id)
    if not model_data:
        raise HTTPException(status_code=404, detail="Model weights not found")

    weights_all = np.array(model_data["weights"], dtype=np.float64)
    w = weights_all[:-1]
    b = float(weights_all[-1])

    X_train, y_train, X_test, y_test, _ = load_wdbc(
        test_size=0.2, random_state=42, l2_normalize=True
    )

    def log_mia_cb(run_id, attack_auc, seed, **kwargs):
        db.log_mia_result(run_id=run_id, attack_auc=attack_auc, seed=seed)

    sweep_results = run_mia_sweep(
        w=w,
        b=b,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        n_seeds=n_seeds,
        log_mia_callback=log_mia_cb,
        run_id=run_id,
    )

    return {
        "run_id": run_id,
        "method": run["method"],
        "epsilon": run["epsilon"],
        "sweep_results": sweep_results,
    }


@app.get("/compare", summary="Aggregated comparison across all completed training runs")
def compare_endpoint():
    summary = db.get_comparison_summary()
    runs = summary["runs"]

    # Pull round histories for completed runs to render overlay charts
    norm_histories = {}
    for r in runs:
        rid = r["run_id"]
        logs = db.get_round_logs(rid)
        norm_histories[rid] = [
            {
                "round": lg["round_number"],
                "dual_norm": lg["dual_norm"],
                "primal_norm": lg["primal_norm"],
                "alpha_value": lg["alpha_value"],
                "test_accuracy": lg["test_accuracy"],
            }
            for lg in logs
        ]

    return {
        "runs": runs,
        "total_runs": len(runs),
        "norm_histories": norm_histories,
    }


# ====================================================================
# STATIC FILE SERVING FOR FRONTEND
# ====================================================================

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def serve_frontend_root():
        index_path = STATIC_DIR / "index.html"
        if index_path.exists():
            return FileResponse(str(index_path))
        return {"message": "Adaptive DP-Norm API Running. Frontend index.html not yet found in static/"}
else:
    @app.get("/")
    def serve_root_fallback():
        return {"message": "Adaptive DP-Norm API Running. UI static assets loading."}

# Mount Image-Based Screening (Extension) router if present
try:
    from image_api import router as image_router
    app.include_router(image_router)
except (ImportError, Exception):
    pass

# Mount Pathology Slide Classifier (BreakHis Extension) router if present
try:
    from histo_api import router as histo_router
    app.include_router(histo_router)
except (ImportError, Exception):
    pass

# Mount AURA-DP 4-Portal Ecosystem router
try:
    from portal_api import router as portal_router
    app.include_router(portal_router)
except (ImportError, Exception) as e:
    print(f"Warning: portal_api router mount failed: {e}")


