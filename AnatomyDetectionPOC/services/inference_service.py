"""Convert individual model responses into one UI/API-friendly result structure."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from PIL import Image

from models.base_classifier import BaseClassifier
from services.measurement_service import MeasurementRecommendationService


@dataclass(frozen=True)
class DisplayPrediction:
    label: str
    score: float | None


@dataclass(frozen=True)
class InferenceResult:
    model: str
    anatomy: str | None
    standard_plane: str | None
    prediction_score: float | None
    top_predictions: tuple[DisplayPrediction, ...]
    inference_time_ms: float
    device: str
    recommended_measurements: tuple[str, ...]
    warnings: tuple[str, ...]
    model_information: dict[str, Any]
    plane_predictions: tuple[DisplayPrediction, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready response shape for a future FastAPI integration."""

        serialized = asdict(self)
        serialized["top_predictions"] = list(serialized["top_predictions"])
        serialized["recommended_measurements"] = list(serialized["recommended_measurements"])
        serialized["warnings"] = list(serialized["warnings"])
        serialized["plane_predictions"] = list(serialized["plane_predictions"])
        return serialized


class InferenceService:
    def __init__(self, measurement_service: MeasurementRecommendationService | None = None) -> None:
        self.measurement_service = measurement_service or MeasurementRecommendationService()

    def analyze(self, classifier: BaseClassifier, image: Image.Image) -> InferenceResult:
        raw_prediction = classifier.predict(image)
        if not raw_prediction.top_predictions:
            raise RuntimeError("The classifier did not return any predictions.")

        primary = raw_prediction.top_predictions[0]
        descriptor = classifier.describe_label(primary.label)
        display_predictions = tuple(
            DisplayPrediction(
                label=classifier.describe_label(prediction.label).display_label,
                score=prediction.score,
            )
            for prediction in raw_prediction.top_predictions
        )
        warnings = ["Research POC only. It does not diagnose, draw calipers, or calculate clinical measurements."]
        if primary.score is not None:
            warnings.insert(0, "Scores are normalized over this model's classes or candidate prompts; they are not clinically calibrated confidence values.")
        accepted = descriptor.supported and (primary.score is None or primary.score >= classifier.low_score_threshold)
        if not descriptor.supported:
            warnings.append(
                "The model returned an unknown or unsupported class. No anatomy, plane, or measurement is reported."
            )
        if primary.score is not None and primary.score < classifier.low_score_threshold:
            warnings.append(
                f"Low model score ({primary.score:.1%}); review manually. The POC suppresses anatomy and measurement suggestions below {classifier.low_score_threshold:.0%}."
            )

        anatomy = descriptor.anatomy if accepted else None
        standard_plane = descriptor.standard_plane if accepted else None
        if accepted and raw_prediction.generated_plane:
            standard_plane = raw_prediction.generated_plane
        plane_predictions = ()
        if accepted and primary.label == "brain" and raw_prediction.plane_predictions:
            plane_predictions = tuple(
                DisplayPrediction(classifier.describe_plane_label(item.label), item.score)
                for item in raw_prediction.plane_predictions
            )
            if plane_predictions[0].score >= classifier.low_score_threshold:
                standard_plane = plane_predictions[0].label
            else:
                warnings.append("Brain subplane score is below the unvalidated POC threshold; the plane is not reported.")
            warnings.append("Brain subplane matching compares only three prompts; it cannot confirm that a standard plane is present.")
        if classifier.model_id == "fetalclip":
            warnings.append("FetalCLIP always ranks its fixed candidate prompts and has no validated unknown detector; a high score can still be wrong.")
        if classifier.model_id == "qwen3_vl_2b":
            warnings.append("Qwen is a general vision-language model, not validated for fetal ultrasound; its generated anatomy and plane can be wrong. No class score or top-three ranking is available.")
        if classifier.model_id == "medgemma2_e4b":
            warnings.append("MedGemma is not validated for fetal ultrasound; its generated anatomy and plane can be wrong. No class score or top-three ranking is available.")
        generative_model = classifier.model_id in {"qwen3_vl_2b", "medgemma2_e4b"}
        measurements = [] if generative_model else self.measurement_service.recommend(anatomy, standard_plane)
        if accepted and not measurements and not generative_model:
            warnings.append(
                "No deterministic measurement recommendation is configured for this anatomy/plane pair."
            )

        information = classifier.get_model_information()
        return InferenceResult(
            model=str(information["name"]),
            anatomy=anatomy,
            standard_plane=standard_plane,
            prediction_score=primary.score,
            top_predictions=display_predictions,
            inference_time_ms=raw_prediction.inference_time_ms,
            device=str(information["device"]),
            recommended_measurements=tuple(measurements),
            warnings=tuple(warnings),
            model_information=information,
            plane_predictions=plane_predictions,
        )
