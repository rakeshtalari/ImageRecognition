from io import BytesIO

from PIL import Image
import pytest

from models.base_classifier import ModelAssetsMissingError
from models.classifiers.medgemma import MedGemmaClassifier
from services.inference_service import InferenceService


def test_missing_weights_give_access_instructions(tmp_path):
    model = MedGemmaClassifier(tmp_path / "missing.litertlm")
    with pytest.raises(ModelAssetsMissingError, match="huggingface-cli login"):
        model.load_model()


def test_generated_result_has_no_score_or_measurement_and_falls_back_to_cpu(monkeypatch):
    model = MedGemmaClassifier()
    monkeypatch.setattr(model, "load_model", lambda: None)
    attempts = []

    def generate(image_bytes, device):
        attempts.append(device)
        with Image.open(BytesIO(image_bytes)) as image:
            assert image.size == (10, 10)
        if device == "gpu":
            raise RuntimeError("GPU unavailable")
        return '{"anatomy":"head", "plane":"transthalamic"}'

    monkeypatch.setattr(model, "_generate", generate)
    result = InferenceService().analyze(model, Image.new("RGB", (10, 10)))
    assert attempts == ["gpu", "cpu"]
    assert result.anatomy == "Fetal Head"
    assert result.standard_plane == "Transthalamic"
    assert result.device == "cpu (LiteRT-LM)"
    assert result.prediction_score is None
    assert not result.recommended_measurements
    assert any("not validated" in warning for warning in result.warnings)
