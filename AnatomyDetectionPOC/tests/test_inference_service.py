from PIL import Image

from models.base_classifier import BaseClassifier, ClassPrediction, LabelDescriptor, ModelPrediction
from services.inference_service import InferenceService


class _StubClassifier(BaseClassifier):
    model_id = "stub"
    low_score_threshold = 0.55

    def __init__(self, score: float, supported: bool = True) -> None:
        self.score = score
        self.supported = supported

    def load_model(self) -> None:
        pass

    def preprocess(self, image: Image.Image):
        return image

    def predict(self, image: Image.Image) -> ModelPrediction:
        return ModelPrediction(
            top_predictions=(
                ClassPrediction("primary", self.score),
                ClassPrediction("other", 1 - self.score),
            ),
            inference_time_ms=12.5,
        )

    def get_supported_classes(self) -> tuple[str, ...]:
        return ("primary", "other")

    def get_model_information(self):
        return {"name": "Stub", "device": "cpu"}

    def describe_label(self, label: str) -> LabelDescriptor:
        if label == "primary":
            return LabelDescriptor(
                "Primary abdomen", "Fetal Abdomen", "Standard abdominal plane", self.supported
            )
        return LabelDescriptor("Other", None, None, False)


def test_above_threshold_prediction_is_normalized_and_recommends_measurement() -> None:
    result = InferenceService().analyze(_StubClassifier(0.8), Image.new("L", (16, 16)))
    assert result.anatomy == "Fetal Abdomen"
    assert result.standard_plane == "Standard abdominal plane"
    assert result.recommended_measurements == ("AC — abdominal circumference",)
    assert result.to_dict()["top_predictions"][0]["label"] == "Primary abdomen"


def test_low_score_suppresses_anatomy_and_measurement_recommendation() -> None:
    result = InferenceService().analyze(_StubClassifier(0.4), Image.new("L", (16, 16)))
    assert result.anatomy is None
    assert result.standard_plane is None
    assert result.recommended_measurements == ()
    assert any("Low model score" in warning for warning in result.warnings)
