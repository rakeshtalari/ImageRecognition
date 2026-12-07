from PIL import Image

from models.base_classifier import ClassPrediction, ModelPrediction
from models.classifiers.fetalclip import FetalCLIPClassifier
from services.inference_service import InferenceService


def test_brain_plane_is_a_separate_ranking_and_not_invented_for_other_anatomy(monkeypatch):
    classifier = FetalCLIPClassifier()
    plane = (ClassPrediction("trans-thalamic", 0.8), ClassPrediction("trans-ventricular", 0.1))
    monkeypatch.setattr(classifier, "predict", lambda image: ModelPrediction((ClassPrediction("brain", 0.9),), 2.0, plane))
    result = InferenceService().analyze(classifier, Image.new("RGB", (4, 4)))
    assert result.anatomy == "Fetal Head"
    assert result.standard_plane == "Transthalamic"
    assert result.plane_predictions[0].label == "Transthalamic"
    monkeypatch.setattr(classifier, "predict", lambda image: ModelPrediction((ClassPrediction("heart", 0.9),), 2.0, plane))
    result = InferenceService().analyze(classifier, Image.new("RGB", (4, 4)))
    assert result.anatomy == "Fetal Heart"
    assert result.standard_plane is None
    assert not result.plane_predictions


def test_low_brain_plane_score_is_not_reported(monkeypatch):
    classifier = FetalCLIPClassifier()
    prediction = ModelPrediction((ClassPrediction("brain", 0.8),), 1.0, (ClassPrediction("trans-thalamic", 0.4),))
    monkeypatch.setattr(classifier, "predict", lambda image: prediction)
    result = InferenceService().analyze(classifier, Image.new("RGB", (4, 4)))
    assert result.standard_plane is None
    assert not result.recommended_measurements
