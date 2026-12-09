"""Prediction and controlled Grad-CAM artifact delivery routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile
from sqlalchemy.orm import Session

from ...core.exceptions import RecordNotFoundError
from ...database.repository import PredictionHistoryRepository
from ...schemas.prediction import PredictionResponse

router = APIRouter(tags=["Prediction"])


def _get_db_session(request: Request):
    yield from request.app.state.db_manager.get_session()


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Classify an uploaded plant leaf image with uncertainty checks and optional Grad-CAM",
)
async def predict_plant_disease(
    request: Request,
    file: UploadFile = File(..., description="Plant leaf image (JPG, JPEG, PNG, or WEBP; max 10 MB)"),
    generate_explanation: bool = Query(
        default=False,
        description="When true, generates approximate Grad-CAM heatmap and overlay URLs.",
    ),
    db: Session = Depends(_get_db_session),
) -> PredictionResponse:
    """Validate upload, run Phase 2 preprocessing + AgriVision-CNN inference, apply uncertainty
    rejection policy, optionally generate Grad-CAM, persist history, and return JSON."""
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    prediction_service = request.app.state.prediction_service
    return await prediction_service.predict(
        upload=file,
        request_id=request_id,
        db=db,
        generate_explanation=generate_explanation,
    )


@router.get(
    "/explanations/{filename}",
    summary="Serve a generated Grad-CAM heatmap or overlay PNG from active artifact storage",
)
def get_explanation_artifact(request: Request, filename: str) -> Response:
    """Serve explanation PNGs strictly via validated filename/object key (blocks traversal)."""
    explanation_service = request.app.state.explanation_service
    object_key = None
    # Look up persisted object key cleanly when filename matches {request_id}_(heatmap|overlay).png
    if "_" in filename:
        req_id = filename.split("_", 1)[0]
        try:
            with request.app.state.db_manager.SessionLocal() as db:
                rec = PredictionHistoryRepository(db).get_by_request_id(req_id)
                if rec is not None:
                    if filename == rec.heatmap_filename:
                        object_key = rec.heatmap_object_key
                    elif filename == rec.overlay_filename:
                        object_key = rec.overlay_object_key
        except Exception:
            object_key = None

    png_bytes = explanation_service.get_artifact_bytes(filename, object_key=object_key)
    if png_bytes is None:
        raise RecordNotFoundError("Requested explanation image was not found.")
    return Response(content=png_bytes, media_type="image/png")
