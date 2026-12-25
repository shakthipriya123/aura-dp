"""
REST API Router Extension for Image-Based Mammogram Screening.
Mounts /image-model endpoints onto FastAPI application.
Endpoints:
  POST /image-model/train       -> trains and saves MammogramCNN, returns real metrics
  POST /image-model/predict     -> accepts uploaded mammogram (PGM, PNG, JPG), returns prediction & confidence
  GET  /image-model/status      -> returns trained model status and evaluation metrics
  GET  /image-model/samples     -> returns list of sample test images from mini-MIAS for 1-click UI testing
  GET  /image-model/sample-image/{ref_num} -> serves the sample mammogram image
"""

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import Response
from PIL import Image

from image_dataset import (
    CLASS_NAMES,
    DATA_DIR,
    IMAGES_DIR,
    parse_mias_metadata,
)
from image_model import (
    METRICS_SAVE_PATH,
    MODEL_SAVE_PATH,
    evaluate_model,
    load_trained_model,
    predict_mammogram,
    train_mammogram_model,
)
from pathway import generate_care_pathway

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"

router = APIRouter(prefix="/image-model", tags=["Image-Based Screening (Extension)"])


# ====================================================================
# API ENDPOINTS
# ====================================================================

@router.get("/status", summary="Get image classifier training status and metrics")
def get_image_model_status():
    is_trained = MODEL_SAVE_PATH.exists()
    metrics = None
    if is_trained and METRICS_SAVE_PATH.exists():
        with open(METRICS_SAVE_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return {
        "is_trained": is_trained,
        "model_architecture": "MobileNetV2 (Transfer Learning with Frozen Backbone)",
        "dataset": "mini-MIAS Mammography (322 grayscale PGM scans)",
        "classes": CLASS_NAMES,
        "metrics": metrics,
        "is_federated": False,
        "is_private": False,
        "clinical_disclaimer": (
            "This module demonstrates the approach's extensibility to image data. "
            "It is a standalone, non-federated, non-differentially-private baseline classifier -- "
            "integrating it with the DP-Norm decentralized privacy framework from Sections 1-5 is "
            "identified as future work, since combining DP noise with CNN training requires additional "
            "stability analysis beyond this project's current scope."
        ),
    }


@router.post("/train", summary="Train MammogramCNN on mini-MIAS dataset")
def trigger_image_training(epochs: int = 6):
    """
    Trains MammogramCNN on mini-MIAS and returns honest test metrics.
    """
    try:
        metrics = train_mammogram_model(epochs=epochs)
        return {
            "status": "completed",
            "epochs": epochs,
            "metrics": metrics,
            "message": "MammogramCNN trained successfully on mini-MIAS dataset.",
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Image model training failed: {str(e)}"
        )


@router.post("/preview", summary="Generate instant browser-compatible PNG preview of any scan (including PGM)")
async def preview_mammogram(file: UploadFile = File(...)):
    """
    Accepts any uploaded scan (PGM, PNG, JPG, BMP) and immediately returns
    a browser-renderable base64 PNG so the user can inspect the original scan before running inference.
    """
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        import io
        import base64
        from PIL import Image
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return {
            "status": "success",
            "filename": file.filename,
            "original_png": b64,
            "width": img.width,
            "height": img.height,
        }
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to generate preview for uploaded scan: {str(e)}",
        )


@router.post("/predict", summary="Classify uploaded mammogram image")
async def predict_image(file: UploadFile = File(...)):
    """
    Accepts an uploaded mammogram file (PGM, PNG, JPG, BMP) and returns:
    predicted class, confidence score %, per-class probabilities, and clinical risk tier.
    """
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        # Run inference using trained model
        result = predict_mammogram(contents)
        result["filename"] = file.filename
        care_pathway = generate_care_pathway(
            risk_tier=result.get("risk_level", ""),
            confidence=result.get("confidence", 0.0),
            predicted_class=result.get("predicted_class", ""),
        )
        result["care_pathway"] = care_pathway
        return result
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to process and classify mammogram image: {str(e)}",
        )


@router.get("/samples", summary="List representative sample mammograms for quick UI testing")
def get_sample_mammograms():
    """
    Returns verified representative samples for Normal, Benign, and Malignant cases
    from mini-MIAS so users can test immediately without searching for mammogram files.
    """
    df = parse_mias_metadata()
    samples = []
    # Pick 2 samples from each class
    for cls_name in CLASS_NAMES:
        class_rows = df[df["label_str"] == cls_name].head(2)
        for _, row in class_rows.iterrows():
            samples.append({
                "ref_num": row["ref_num"],
                "true_class": row["label_str"],
                "abnormality": row["abnormality"],
                "tissue_type": row["tissue_type"],
                "preview_url": f"/image-model/sample-image/{row['ref_num']}",
            })
    return {"samples": samples}


@router.get("/sample-image/{ref_num}", summary="Serve sample mammogram image as PNG for UI preview")
def get_sample_image(ref_num: str):
    """Converts PGM mammogram to PNG on the fly for web browser rendering."""
    img_path = IMAGES_DIR / f"{ref_num}.pgm"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found")

    try:
        img = Image.open(img_path).convert("L")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return Response(content=buf.getvalue(), media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to render sample: {str(e)}")
