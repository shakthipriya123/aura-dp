"""
REST API Router Extension for BreakHis Histopathology Slide Classification.
Mounts /histo-model endpoints onto FastAPI application.

Endpoints:
  GET  /histo-model/status            -> training status & real evaluation metrics
  POST /histo-model/train             -> trains HistoSlideCNN on BreakHis 40X slides
  POST /histo-model/predict           -> accepts uploaded microscope slide (PNG, JPG, BMP)
  GET  /histo-model/samples           -> returns representative sample slides for 1-click UI testing
  GET  /histo-model/sample-image/{id} -> serves sample slide image PNG for UI preview
"""

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import Response
from PIL import Image

from histo_dataset import (
    CLASS_NAMES,
    DATA_DIR,
    scan_breakhis_directory,
)
from histo_model import (
    METRICS_SAVE_PATH,
    MODEL_SAVE_PATH,
    evaluate_model,
    load_trained_model,
    predict_histo_slide,
    train_histo_model,
)
from pathway import generate_care_pathway

router = APIRouter(prefix="/histo-model", tags=["Pathology Slide Classifier (BreakHis Extension)"])


# ====================================================================
# API ENDPOINTS
# ====================================================================

@router.get("/status", summary="Get pathology slide classifier training status and metrics")
def get_histo_status():
    is_trained = MODEL_SAVE_PATH.exists()
    metrics = None
    if is_trained and METRICS_SAVE_PATH.exists():
        with open(METRICS_SAVE_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return {
        "is_trained": is_trained,
        "model_architecture": "MobileNetV2 (Transfer Learning Binary Classifier for Histopathology)",
        "dataset": "BreakHis Breast Cancer Biopsy Slides (40X Magnification)",
        "classes": CLASS_NAMES,
        "metrics": metrics,
        "is_federated": False,
        "is_private": False,
        "clinical_disclaimer": (
            "This module is a standalone, non-federated, non-differentially-private histopathological baseline classifier "
            "trained on the BreakHis breast cancer biopsy dataset. It demonstrates multimodal extensibility to digital pathology."
        ),
    }


@router.post("/train", summary="Train HistoSlideCNN on BreakHis 40X slides")
def trigger_histo_training(epochs: int = 6):
    """Trains HistoSlideCNN on BreakHis 40X dataset and returns real metrics."""
    try:
        metrics = train_histo_model(epochs=epochs, magnification="40X")
        return {
            "status": "completed",
            "epochs": epochs,
            "metrics": metrics,
            "message": "HistoSlideCNN trained successfully on BreakHis 40X slides.",
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Histopathology model training failed: {str(e)}"
        )


@router.post("/preview", summary="Generate instant browser-compatible PNG preview of slide")
async def preview_histo(file: UploadFile = File(...)):
    """
    Accepts any uploaded microscope slide (PNG, JPG, BMP) and immediately returns
    a browser-renderable base64 PNG so the user can inspect the original slide before running inference.
    """
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded slide file is empty.")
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
            detail=f"Failed to generate preview for uploaded slide: {str(e)}",
        )


@router.post("/predict", summary="Classify uploaded histopathology slide image")
async def predict_histo(file: UploadFile = File(...)):
    """
    Accepts an uploaded histopathology microscope slide (PNG, JPG, BMP) and returns:
    predicted class, confidence score %, per-class probabilities, clinical risk tier, and care pathway.
    """
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded slide file is empty.")

        # Run inference using trained model
        result = predict_histo_slide(contents)
        result["filename"] = file.filename

        # Generate simulated clinical care pathway with Stage 4 (Pathology) completed
        care_pathway = generate_care_pathway(
            risk_tier=result.get("risk_level", ""),
            confidence=result.get("confidence", 0.0),
            predicted_class=result.get("predicted_class", ""),
            source_modality="histopathology",
        )
        result["care_pathway"] = care_pathway
        return result
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to process and classify histopathology slide: {str(e)}",
        )


@router.get("/samples", summary="List representative sample slides for quick UI testing")
def get_sample_slides():
    """
    Returns verified representative sample slides for Benign and Malignant cases
    from BreakHis 40X for 1-click testing.
    """
    df = scan_breakhis_directory(DATA_DIR, magnification="40X")
    if df.empty:
        df = scan_breakhis_directory(DATA_DIR, magnification=None)

    samples = []
    
    # Priority subtypes for clinical demonstration
    subtypes_to_pick = [
        ("ductal_carcinoma", "Malignant: Ductal Carcinoma 40X (SOB_M_DC)"),
        ("lobular_carcinoma", "Malignant: Lobular Carcinoma 40X (SOB_M_LC)"),
        ("fibroadenoma", "Benign: Fibroadenoma 40X (SOB_B_F)"),
        ("adenosis", "Benign: Adenosis 40X (SOB_B_A)"),
    ]
    for st, label in subtypes_to_pick:
        match = df[df["subtype"] == st]
        if not match.empty:
            row = match.iloc[0]
            samples.append({
                "slide_id": row["slide_id"],
                "shortcut": row["slide_id"].split("-")[0] if "-" in row["slide_id"] else row["slide_id"],
                "display_name": label,
                "true_class": row["label_str"],
                "subtype": row["subtype"],
                "magnification": row["magnification"],
                "preview_url": f"/histo-model/sample-image/{row['slide_id']}",
            })
    
    if len(samples) < 2:
        for cls_name in CLASS_NAMES:
            match = df[df["label_str"] == cls_name].head(2)
            for _, row in match.iterrows():
                samples.append({
                    "slide_id": row["slide_id"],
                    "shortcut": row["slide_id"],
                    "display_name": f"Sample {row['label_str']} ({row['slide_id']})",
                    "true_class": row["label_str"],
                    "subtype": row.get("subtype", "Unknown"),
                    "magnification": row.get("magnification", "40X"),
                    "preview_url": f"/histo-model/sample-image/{row['slide_id']}",
                })
    return {"samples": samples}


@router.get("/sample-image/{slide_id}", summary="Serve sample slide image as PNG for UI preview")
def get_sample_slide_image(slide_id: str):
    """Converts/serves sample histopathology slide as PNG for web browser rendering."""
    df = scan_breakhis_directory(DATA_DIR, magnification=None)
    if df.empty:
        raise HTTPException(status_code=404, detail="No BreakHis slide dataset found")

    # 1. Exact slide_id match
    match = df[df["slide_id"] == slide_id]

    # 2. Prefix / Substring match (e.g. 'SOB_M_DC' matching 'SOB_M_DC-14-2523-40-001')
    if match.empty:
        match = df[df["slide_id"].str.contains(slide_id, case=False, na=False)]

    # 3. Subtype match (e.g. 'ductal_carcinoma', 'fibroadenoma')
    if match.empty:
        match = df[df["subtype"].str.contains(slide_id, case=False, na=False)]

    # 4. Class match (e.g. 'Benign', 'Malignant')
    if match.empty:
        match = df[df["label_str"].str.lower() == slide_id.lower()]

    # 5. Fallback to first available slide
    if match.empty:
        match = df.head(1)

    img_path = Path(match.iloc[0]["file_path"])
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Slide image file not found on disk")

    try:
        img = Image.open(img_path).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return Response(content=buf.getvalue(), media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to render slide: {str(e)}")
