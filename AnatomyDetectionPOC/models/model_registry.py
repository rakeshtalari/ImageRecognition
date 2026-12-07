"""Single place where available classifiers are registered for the user interface."""

from __future__ import annotations

from models.base_classifier import BaseClassifier
from models.classifiers.sononet import SonoNet16Classifier
from models.classifiers.fetalclip import FetalCLIPClassifier
from models.classifiers.qwen_vl import QwenVLClassifier
from models.classifiers.medgemma import MedGemmaClassifier


MODEL_OPTIONS = {
    "sononet16": {
        "label": "SonoNet-16 (local, official Apache-2.0 weights)",
        "factory": SonoNet16Classifier,
    },
    "fetalclip": {"label": "FetalCLIP (local, non-commercial)", "factory": FetalCLIPClassifier},
    "qwen3_vl_2b": {"label": "Qwen3-VL-2B (local, general vision)", "factory": QwenVLClassifier},
    "medgemma2_e4b": {"label": "MedGemma 2 E4B (local, gated)", "factory": MedGemmaClassifier},
}


def available_model_ids() -> tuple[str, ...]:
    return tuple(MODEL_OPTIONS)


def display_name(model_id: str) -> str:
    return str(MODEL_OPTIONS[model_id]["label"])


def create_classifier(model_id: str) -> BaseClassifier:
    try:
        factory = MODEL_OPTIONS[model_id]["factory"]
    except KeyError as exc:
        raise ValueError(f"Model '{model_id}' is not registered.") from exc
    return factory()  # type: ignore[operator]
