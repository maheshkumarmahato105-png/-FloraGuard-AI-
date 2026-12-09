"""Clean response builders mapping internal service results to sanitized Pydantic schemas."""

from __future__ import annotations

from datetime import datetime
import json
from typing import Any, Dict, List, Optional

from ..database.models import PredictionHistory
from ..schemas.history import HistoryRecordResponse
from ..schemas.prediction import (
    DiseaseInformation,
    ExplanationOutput,
    PredictionDetail,
    PredictionResponse,
    TopPredictionItem,
    UncertaintyMetrics,
)


def build_explanation_url(api_prefix: str, filename: Optional[str]) -> Optional[str]:
    """Return a safe relative API URL for a generated Grad-CAM artifact (never a local path)."""
    if not filename:
        return None
    safe_name = filename.split("/")[-1].split("\\")[-1]
    return f"{api_prefix}/explanations/{safe_name}"


HARD_REJECTION_STATUSES = (
    "non_plant",
    "poor_quality",
    "poor_image_quality",
    "leaf_verification_unavailable",
    "unsupported_plant",
    "model_unavailable",
)


def build_prediction_response(
    request_id: str,
    created_at: datetime,
    model_name: str,
    checkpoint_id: str,
    inference_device: str,
    uncertainty: Dict[str, Any],
    status: str = "success",
    message: Optional[str] = None,
    prediction: Optional[Dict[str, Any]] = None,
    explanation: Optional[Dict[str, Any]] = None,
    disease_info: Optional[Dict[str, Any]] = None,
    calibration_temperature: Optional[float] = None,
    calibration_note: Optional[str] = None,
    api_prefix: str = "/api/v1",
) -> PredictionResponse:
    """Build PredictionResponse for accepted, borderline, uncertain-with-candidates, or hard-rejected uploads."""
    uncertainty_schema = UncertaintyMetrics(
        entropy=float(uncertainty.get("entropy", 0.0)),
        margin=float(uncertainty.get("margin", 0.0)),
        max_probability=float(uncertainty.get("max_probability", 0.0)),
        is_uncertain=bool(uncertainty.get("is_uncertain", True)),
        confidence_tier=uncertainty.get("confidence_tier"),
        ood_detected=uncertainty.get("ood_detected"),
        max_logit=uncertainty.get("max_logit"),
        logit_gap_mean=uncertainty.get("logit_gap_mean"),
        energy=uncertainty.get("energy"),
        species_consistent=uncertainty.get("species_consistent"),
        rejection_reasons=list(uncertainty.get("rejection_reasons", [])),
    )

    if status in HARD_REJECTION_STATUSES or prediction is None:
        effective_status = (
            status
            if status in HARD_REJECTION_STATUSES
            else "uncertain"
        )
        default_message = (
            "The image could not be classified reliably. "
            "Please capture a clear, well-lit close-up of a single plant leaf."
        )
        return PredictionResponse(
            request_id=request_id,
            status=effective_status,
            message=message or default_message,
            prediction=None,
            uncertainty=uncertainty_schema,
            explanation=None,
            disease_information=None,
            model_name=model_name,
            checkpoint_id=checkpoint_id,
            inference_device=inference_device,
            calibration_temperature=calibration_temperature,
            calibration_note=calibration_note,
            created_at=created_at,
        )

    top_items = [TopPredictionItem(**item) for item in prediction.get("top_predictions", [])]
    pred_schema = PredictionDetail(
        class_name=prediction["class_name"],
        display_name=prediction["display_name"],
        plant_name=prediction["plant_name"],
        disease_name=prediction["disease_name"],
        confidence=float(prediction["confidence"]),
        top_predictions=top_items,
        is_healthy=bool(prediction["is_healthy"]),
    )

    exp_schema = None
    if explanation is not None:
        exp_schema = ExplanationOutput(
            available=bool(explanation.get("available", False)),
            requested=bool(explanation.get("requested", False)),
            method=str(explanation.get("method", "Grad-CAM")),
            heatmap_url=build_explanation_url(api_prefix, explanation.get("heatmap_filename")),
            overlay_url=build_explanation_url(api_prefix, explanation.get("overlay_filename")),
            note=str(
                explanation.get(
                    "note",
                    "Grad-CAM highlights approximate AI attention regions and is NOT a verified "
                    "pixel-level disease segmentation mask.",
                )
            ),
        )

    disease_schema = None
    if disease_info:
        d_payload = dict(disease_info)
        if uncertainty_schema.is_uncertain:
            d_payload["advisory_only"] = True
        disease_schema = DiseaseInformation(**d_payload)

    if status == "uncertain" or uncertainty_schema.is_uncertain:
        effective_status = "uncertain"
    elif status in ("healthy", "disease_detected"):
        effective_status = status
    else:
        effective_status = "success"

    return PredictionResponse(
        request_id=request_id,
        status=effective_status,
        message=message,
        prediction=pred_schema,
        uncertainty=uncertainty_schema,
        explanation=exp_schema,
        disease_information=disease_schema,
        model_name=model_name,
        checkpoint_id=checkpoint_id,
        inference_device=inference_device,
        calibration_temperature=calibration_temperature,
        calibration_note=calibration_note,
        created_at=created_at,
    )


def serialize_history_record(
    record: PredictionHistory,
    api_prefix: str = "/api/v1",
    disease_info: Optional[Dict[str, Any]] = None,
) -> HistoryRecordResponse:
    """Convert a SQLAlchemy PredictionHistory row into a safe API response."""
    top_preds: List[TopPredictionItem] = []
    if record.top_predictions_json:
        try:
            raw = json.loads(record.top_predictions_json)
            top_preds = [TopPredictionItem(**item) for item in raw]
        except Exception:
            top_preds = []

    disease_schema = None
    if disease_info and (
        record.status in ("success", "healthy", "disease_detected")
        or (record.status == "uncertain" and record.predicted_class)
    ):
        d_payload = dict(disease_info)
        if record.is_uncertain or record.status == "uncertain":
            d_payload["advisory_only"] = True
        disease_schema = DiseaseInformation(**d_payload)

    return HistoryRecordResponse(
        request_id=record.request_id,
        created_at=record.created_at,
        status=record.status,
        predicted_class=record.predicted_class,
        is_healthy=record.is_healthy,
        confidence=record.confidence,
        top_predictions=top_preds,
        entropy=float(record.entropy),
        margin=float(record.margin),
        is_uncertain=bool(record.is_uncertain),
        rejection_reason=record.rejection_reason,
        model_name=record.model_name,
        checkpoint_id=record.checkpoint_id,
        image_id=record.image_id,
        explanation_available=bool(record.explanation_available),
        explanation_method=record.explanation_method,
        heatmap_url=build_explanation_url(api_prefix, record.heatmap_filename),
        overlay_url=build_explanation_url(api_prefix, record.overlay_filename),
        disease_information=disease_schema,
    )
