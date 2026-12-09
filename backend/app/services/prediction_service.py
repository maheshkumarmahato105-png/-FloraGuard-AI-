"""End-to-end prediction orchestration service (Phase 7).

Coordinates image validation -> Phase 2 preprocessing -> AgriVision-CNN inference ->
top-K ranking -> uncertainty rejection policy -> optional Grad-CAM -> disease info ->
SQLite history logging -> sanitized response construction.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from fastapi import UploadFile
import numpy as np
from sqlalchemy.orm import Session

from ..core.config import Settings
from ..core.exceptions import ModelUnavailableError
from ..schemas.prediction import PredictionResponse
from ..utils.response_builder import build_prediction_response
from .disease_information_service import DiseaseInformationService
from .explanation_service import ExplanationService
from .history_service import HistoryService
from .image_service import ImageService
from .leaf_validation_service import LeafValidationService
from .model_service import ModelService
from .uncertainty_service import UncertaintyService


class PredictionService:
    """Orchestrates the complete /api/v1/predict request lifecycle."""

    def __init__(
        self,
        settings: Settings,
        model_service: ModelService,
        image_service: ImageService,
        uncertainty_service: UncertaintyService,
        explanation_service: ExplanationService,
        disease_info_service: DiseaseInformationService,
        history_service: HistoryService,
        leaf_validation_service: Optional[LeafValidationService] = None,
    ) -> None:
        self.settings = settings
        self.model_service = model_service
        self.image_service = image_service
        self.uncertainty_service = uncertainty_service
        self.explanation_service = explanation_service
        self.disease_info_service = disease_info_service
        self.history_service = history_service
        self.leaf_validation_service = leaf_validation_service or LeafValidationService()

    async def predict(
        self,
        upload: UploadFile,
        request_id: str,
        db: Session,
        generate_explanation: bool = False,
    ) -> PredictionResponse:
        # 1. Fail fast with HTTP 503 if no verified trained model is loaded
        if not self.model_service.is_ready:
            raise ModelUnavailableError(self.model_service.status_detail)

        # 2. Validate & decode uploaded image safely
        decoded = await self.image_service.process_upload(upload, request_id=request_id)

        # 2b. Validate image quality and confirm botanical plant leaf presence
        validation = self.leaf_validation_service.validate_image(decoded.rgb_image)
        if not validation.is_valid_leaf:
            rejection_uncertainty = {
                "entropy": 0.0,
                "margin": 0.0,
                "max_probability": 0.0,
                "is_uncertain": True,
                "rejection_reasons": validation.rejection_reasons,
            }
            record = self.history_service.record_prediction(
                db=db,
                request_id=request_id,
                status=validation.status,
                uncertainty=rejection_uncertainty,
                model_name=self.model_service.model_name,
                checkpoint_id=self.model_service.checkpoint_id or "unavailable",
                image_id=decoded.image_id,
                image_retained=self.settings.retain_uploaded_images,
                prediction=None,
                explanation=None,
            )
            return build_prediction_response(
                request_id=request_id,
                created_at=record.created_at or datetime.now(timezone.utc),
                model_name=self.model_service.model_name,
                checkpoint_id=self.model_service.checkpoint_id or "unavailable",
                inference_device=self.model_service.device.type,
                uncertainty=rejection_uncertainty,
                status=validation.status,
                message=validation.message,
                prediction=None,
                explanation=None,
                disease_info=None,
                api_prefix=self.settings.api_v1_prefix,
            )

        # 3. Apply exact Phase 2 deterministic preprocessing & run model inference
        input_tensor = self.model_service.preprocess_image(decoded.rgb_image)
        raw_logits, probs = self.model_service.predict_tensor(input_tensor)

        # 4. Build top-K candidates first so uncertainty evaluation can check species agreement
        k = min(self.settings.top_k_predictions, len(self.model_service.class_names))
        top_indices = np.argsort(probs)[::-1][:k]
        top_predictions = []
        for idx in top_indices:
            cls_name = self.model_service.class_names[int(idx)]
            meta = self.model_service.get_class_metadata(cls_name)
            top_predictions.append(
                {
                    "class_name": meta["class_name"],
                    "display_name": meta["display_name"],
                    "plant_name": meta["plant_name"],
                    "disease_name": meta["disease_name"],
                    "is_healthy": meta["is_healthy"],
                    "confidence": round(float(probs[int(idx)]), 6),
                }
            )

        best_idx = int(top_indices[0])
        best_pred = top_predictions[0]
        prediction_payload = {
            "class_name": best_pred["class_name"],
            "display_name": best_pred["display_name"],
            "plant_name": best_pred["plant_name"],
            "disease_name": best_pred["disease_name"],
            "confidence": best_pred["confidence"],
            "is_healthy": best_pred["is_healthy"],
            "top_predictions": top_predictions,
        }

        # 5. Evaluate uncertainty, OOD gate, species consistency, and confidence tier
        uncertainty = self.uncertainty_service.evaluate(
            probs,
            raw_logits=raw_logits,
            top_k_species=[item["plant_name"] for item in top_predictions],
        )

        checkpoint_id = self.model_service.checkpoint_id or "unavailable"
        model_name = self.model_service.model_name
        device_type = self.model_service.device.type
        cal_temp = round(float(self.model_service.temperature), 4)
        calibration_note = (
            f"Softmax scores scaled at T={cal_temp} (Track B field-adapted checkpoint; PlantVillage test "
            "ECE=0.0270; PlantDoc field test N=236 ECE=0.1303). AI confidence is not guaranteed accuracy."
        )

        # 6. Optional Grad-CAM explanation (failure-tolerant)
        if generate_explanation:
            explanation_payload = self.explanation_service.generate_gradcam(
                rgb_image=decoded.rgb_image,
                input_tensor=input_tensor,
                target_class_idx=best_idx,
                request_id=request_id,
            )
        else:
            explanation_payload = {
                "available": False,
                "requested": False,
                "method": "Grad-CAM",
                "heatmap_filename": None,
                "overlay_filename": None,
                "note": "Explanation was not requested. Pass generate_explanation=true to compute approximate Grad-CAM attention maps.",
            }

        # 7. Retrieve educational disease / symptom / advisory metadata
        disease_info = self.disease_info_service.get_information(
            canonical_class=best_pred["class_name"],
            plant_name=best_pred["plant_name"],
            disease_name=best_pred["disease_name"],
            is_healthy=best_pred["is_healthy"],
        )

        # 8. Determine honest status and user-facing framing
        advisory_message: Optional[str] = None
        if uncertainty["is_uncertain"]:
            prediction_status = "uncertain"
            if disease_info is not None:
                disease_info = dict(disease_info)
                disease_info["advisory_only"] = True
                disease_info["disclaimer"] = (
                    "Advisory only (uncertain prediction) — NOT a confirmed diagnosis. "
                    "Verify physical symptoms carefully and consult an agronomist before any treatment. "
                    + str(disease_info.get("disclaimer", ""))
                )
            if uncertainty.get("ood_detected") or uncertainty.get("species_consistent") is False:
                advisory_message = (
                    "Low reliability / out-of-domain signal or mixed species candidates detected. "
                    "Treat the possibilities below strictly as unreliable hypotheses — NOT a confirmed diagnosis."
                )
            else:
                advisory_message = (
                    "Model confidence or top-2 separation is low for this valid leaf photo. "
                    "Review the top-3 leading possibilities and verify symptoms before acting."
                )
        else:
            prediction_status = "healthy" if best_pred["is_healthy"] else "disease_detected"
            if uncertainty.get("confidence_tier") == "moderate":
                advisory_message = (
                    "Moderate AI confidence: the leaf passed reliability checks, but inspect the top-3 "
                    "possibilities and symptom notes carefully."
                )

        # 9. Persist history record (keeps top-3 candidates for valid leaf scans)
        record = self.history_service.record_prediction(
            db=db,
            request_id=request_id,
            status=prediction_status,
            uncertainty=uncertainty,
            model_name=model_name,
            checkpoint_id=checkpoint_id,
            image_id=decoded.image_id,
            image_retained=self.settings.retain_uploaded_images,
            prediction=prediction_payload,
            explanation=explanation_payload,
        )

        return build_prediction_response(
            request_id=request_id,
            created_at=record.created_at or datetime.now(timezone.utc),
            model_name=model_name,
            checkpoint_id=checkpoint_id,
            inference_device=device_type,
            uncertainty=uncertainty,
            status=prediction_status,
            message=advisory_message,
            prediction=prediction_payload,
            explanation=explanation_payload,
            disease_info=disease_info,
            calibration_temperature=cal_temp,
            calibration_note=calibration_note,
            api_prefix=self.settings.api_v1_prefix,
        )
