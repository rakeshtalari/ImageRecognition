"""Local Qwen3-VL 2B adapter; language output has no class probability."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from PIL import Image

from models.base_classifier import BaseClassifier, ClassPrediction, LabelDescriptor, ModelAssetsMissingError, ModelPrediction

LABELS = {
    "head": LabelDescriptor("Fetal head / brain", "Fetal Head", None),
    "abdomen": LabelDescriptor("Fetal abdomen", "Fetal Abdomen", None),
    "femur": LabelDescriptor("Fetal femur", "Fetal Femur", None),
    "spine": LabelDescriptor("Fetal spine", "Fetal Spine", None),
    "heart": LabelDescriptor("Fetal heart", "Fetal Heart", None),
    "kidney": LabelDescriptor("Fetal kidney", "Fetal Kidneys", None),
    "face": LabelDescriptor("Fetal face", "Fetal Face", None),
    "unknown": LabelDescriptor("Unknown / other", None, None, False),
}
PLANES = {"transthalamic": "Transthalamic", "transcerebellar": "Transcerebellar", "transventricular": "Transventricular"}
PROMPT = (
    'This is an ultrasound image for research. Identify the main fetal anatomy visible. '
    'Choose anatomy from: head, abdomen, femur, spine, heart, kidney, face, unknown. '
    'If uncertain or none applies choose unknown. For head only, choose plane from '
    'transthalamic, transcerebellar, transventricular, unknown. Otherwise use unknown. '
    'Return only JSON with two string keys: "anatomy" and "plane".'
)


def parse_response(text: str) -> tuple[str, str | None]:
    """Accept only the requested vocabulary; reject prose and malformed output."""
    value = text.strip()
    if value.startswith("```json") and value.endswith("```"):
        value = value[7:-3].strip()
    elif value.startswith("```") and value.endswith("```"):
        value = value[3:-3].strip()
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return "unknown", None
    if not isinstance(parsed, dict):
        return "unknown", None
    anatomy = parsed.get("anatomy")
    plane = parsed.get("plane")
    if not isinstance(anatomy, str) or anatomy.strip().lower() not in LABELS:
        return "unknown", None
    anatomy = anatomy.strip().lower()
    plane_key = plane.strip().lower() if isinstance(plane, str) else "unknown"
    return anatomy, PLANES.get(plane_key) if anatomy == "head" else None


class QwenVLClassifier(BaseClassifier):
    model_id = "qwen3_vl_2b"

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir or Path(__file__).resolve().parents[2] / "weights" / "qwen3-vl-2b"
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self._model = None
        self._processor = None

    def load_model(self) -> None:
        if self._model is not None:
            return
        if not (self.model_dir / "model.safetensors").is_file():
            raise ModelAssetsMissingError("Qwen weights are missing. Run `./.venv/bin/python scripts/download_qwen_assets.py` (about 4.3 GB).")
        try:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise ModelAssetsMissingError("Qwen dependencies are missing. Run `./.venv/bin/python -m pip install -r requirements.txt`.") from exc
        # Half precision keeps this 2B model feasible on an 8 GB Mac.
        self._processor = AutoProcessor.from_pretrained(str(self.model_dir), local_files_only=True, min_pixels=128 * 28 * 28, max_pixels=256 * 28 * 28)
        model = Qwen3VLForConditionalGeneration.from_pretrained(str(self.model_dir), local_files_only=True, torch_dtype=torch.float16, low_cpu_mem_usage=True)
        try:
            self._model = model.eval().to(self.device)
        except RuntimeError:
            if self.device.type != "mps":
                raise
            self.device = torch.device("cpu")
            self._model = model.eval().to(self.device)

    def preprocess(self, image: Image.Image) -> Any:
        if self._processor is None:
            raise RuntimeError("Load the Qwen model before preprocessing.")
        messages = [{"role": "user", "content": [{"type": "image", "image": image.convert("RGB")}, {"type": "text", "text": PROMPT}]}]
        return self._processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(self.device)

    def predict(self, image: Image.Image) -> ModelPrediction:
        self.load_model()
        inputs = self.preprocess(image)
        if self.device.type == "mps":
            torch.mps.synchronize()
        start = perf_counter()
        try:
            with torch.inference_mode():
                output = self._model.generate(**inputs, max_new_tokens=64, do_sample=False)
            if self.device.type == "mps":
                torch.mps.synchronize()
        except RuntimeError:
            if self.device.type != "mps":
                raise
            self.device = torch.device("cpu")
            self._model.to(self.device)
            return self.predict(image)
        elapsed = (perf_counter() - start) * 1000
        text = self._processor.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        anatomy, plane = parse_response(text)
        return ModelPrediction((ClassPrediction(anatomy, None),), elapsed, generated_plane=plane)

    def get_supported_classes(self) -> tuple[str, ...]:
        return tuple(LABELS)

    def describe_label(self, label: str) -> LabelDescriptor:
        return LABELS[label]

    def get_model_information(self) -> dict[str, Any]:
        return {
            "name": "Qwen3-VL-2B-Instruct", "architecture": "General-purpose 2B vision-language model",
            "weights": "Official 4.3 GB Qwen checkpoint, local inference", "license": "Apache-2.0",
            "input": "RGB image and constrained text prompt", "device": self.device.type,
            "supported_classes": list(LABELS),
            "limitations": ["General-purpose model; not validated for fetal ultrasound anatomy or plane classification.",
                            "One generated label, no validated class scores or top-three ranking.",
                            "Can hallucinate anatomy or plane even when instructed to answer unknown.",
                            "The listed labels are this POC's prompt choices, not validated model classes."],
        }
