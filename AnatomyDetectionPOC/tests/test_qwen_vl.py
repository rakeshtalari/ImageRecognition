from PIL import Image

from models.base_classifier import ClassPrediction, ModelPrediction
from models.classifiers.qwen_vl import QwenVLClassifier, parse_response
from services.inference_service import InferenceService


def test_strict_generated_output_mapping():
    assert parse_response('{"anatomy":"head", "plane":"transthalamic"}') == ("head", "Transthalamic")
    assert parse_response('{"anatomy":"heart", "plane":"transthalamic"}') == ("heart", None)
    assert parse_response('this is certainly a head') == ("unknown", None)
    assert parse_response('{"anatomy":"arm", "plane":"unknown"}') == ("unknown", None)


def test_generated_answer_has_no_fabricated_score_or_measurements(monkeypatch):
    classifier = QwenVLClassifier()
    prediction = ModelPrediction((ClassPrediction("head", None),), 30.0, generated_plane="Transthalamic")
    monkeypatch.setattr(classifier, "predict", lambda image: prediction)
    result = InferenceService().analyze(classifier, Image.new("RGB", (10, 10)))
    assert result.anatomy == "Fetal Head"
    assert result.standard_plane == "Transthalamic"
    assert result.prediction_score is None
    assert len(result.top_predictions) == 1
    assert result.recommended_measurements == ()
    assert any("not validated" in warning for warning in result.warnings)
