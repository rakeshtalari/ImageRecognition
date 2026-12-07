"""FetalCLIP zero-shot classifier using the authors' prompts and checkpoint.

FetalCLIP checkpoint, prompts and upstream implementation: Maani et al.,
https://github.com/BioMedIA-MBZUAI/FetalCLIP, CC BY-NC 4.0.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from models.base_classifier import BaseClassifier, ClassPrediction, LabelDescriptor, ModelAssetsMissingError, ModelPrediction


CONFIG = {
    "embed_dim": 768,
    "vision_cfg": {"image_size": 224, "layers": 24, "width": 1024, "patch_size": 14},
    "text_cfg": {"context_length": 117, "vocab_size": 49408, "width": 768, "heads": 12, "layers": 12},
}

DESCRIPTORS = {
    "abdomen": LabelDescriptor("Fetal abdomen", "Fetal Abdomen", None),
    "brain": LabelDescriptor("Fetal brain / head", "Fetal Head", None),
    "femur": LabelDescriptor("Fetal femur", "Fetal Femur", None),
    "heart": LabelDescriptor("Fetal heart", "Fetal Heart", None),
    "kidney": LabelDescriptor("Fetal kidney", "Fetal Kidneys", None),
    "lips_nose": LabelDescriptor("Fetal lips and nose", "Fetal Face", None),
    "profile_patient": LabelDescriptor("Fetal profile", "Fetal Face", None),
    "spine": LabelDescriptor("Fetal spine", "Fetal Spine", None),
    "cervix": LabelDescriptor("Maternal cervix", "Maternal Cervix", None),
}
PLANES = {"trans-thalamic": "Transthalamic", "trans-cerebellum": "Transcerebellar", "trans-ventricular": "Transventricular"}


class FetalCLIPClassifier(BaseClassifier):
    model_id = "fetalclip"
    low_score_threshold = 0.55  # heuristic only; not calibrated for this model

    def __init__(self, assets_dir: Path | None = None) -> None:
        self.assets_dir = assets_dir or Path(__file__).resolve().parents[2] / "weights"
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self._model = None
        self._transform = None
        self._text_features = {}
        self._labels = {}

    def load_model(self) -> None:
        if self._model is not None:
            return
        files = ["FetalCLIP_weights.pt", "fetalclip_anatomy_prompts.json", "fetalclip_brain_prompts.json"]
        if any(not (self.assets_dir / name).is_file() for name in files):
            raise ModelAssetsMissingError("FetalCLIP assets are missing. Run `./.venv/bin/python scripts/download_fetalclip_assets.py` (1.71 GB; CC BY-NC 4.0).")
        try:
            import open_clip
        except ImportError as exc:
            raise ModelAssetsMissingError("FetalCLIP dependencies are missing. Run `./.venv/bin/python -m pip install -r requirements.txt`.") from exc
        open_clip.factory._MODEL_CONFIGS["FetalCLIP"] = CONFIG
        model, _, transform = open_clip.create_model_and_transforms("FetalCLIP", pretrained=str(self.assets_dir / files[0]), device="cpu")
        tokenizer = open_clip.get_tokenizer("FetalCLIP")
        try:
            model = model.eval().to(self.device)
            with torch.inference_mode():
                for group, filename in (("anatomy", files[1]), ("plane", files[2])):
                    with (self.assets_dir / filename).open(encoding="utf-8") as file:
                        prompts = json.load(file)
                    expected = set(DESCRIPTORS if group == "anatomy" else PLANES)
                    if set(prompts) != expected:
                        raise ValueError(f"Unexpected FetalCLIP {group} prompt classes; re-download official assets.")
                    self._labels[group] = tuple(prompts)
                    features = []
                    for sentences in prompts.values():
                        encoded = model.encode_text(tokenizer(sentences).to(self.device))
                        features.append(F.normalize(F.normalize(encoded, dim=-1).mean(dim=0), dim=0))
                    self._text_features[group] = torch.stack(features)
        except RuntimeError as exc:
            if self.device.type != "mps":
                raise
            # Do not silently claim GPU use if a Metal operator is unsupported.
            self.device = torch.device("cpu")
            self._text_features.clear()
            self._labels.clear()
            del model
            # Reload using CPU without trying MPS again on this classifier instance.
            return self.load_model()
        self._model, self._transform = model, transform

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        if self._transform is None:
            raise RuntimeError("FetalCLIP model must be loaded before preprocessing.")
        image = image.convert("RGB")
        width, height = image.size
        size = max(width, height)
        padded = Image.new("RGB", (size, size), (0, 0, 0))
        padded.paste(image, ((size - width) // 2, (size - height) // 2))
        return self._transform(padded).unsqueeze(0).to(self.device)

    def predict(self, image: Image.Image) -> ModelPrediction:
        self.load_model()
        tensor = self.preprocess(image)
        if self.device.type == "mps":
            torch.mps.synchronize()
        started = perf_counter()
        try:
            with torch.inference_mode():
                features = F.normalize(self._model.encode_image(tensor), dim=-1)
                ranked = {}
                for group in ("anatomy", "plane"):
                    scores = (100.0 * features @ self._text_features[group].T).softmax(dim=-1)[0].cpu()
                    indices = scores.argsort(descending=True)[:3].tolist()
                    ranked[group] = tuple(ClassPrediction(self._labels[group][i], float(scores[i])) for i in indices)
            if self.device.type == "mps":
                torch.mps.synchronize()
        except RuntimeError:
            if self.device.type != "mps":
                raise
            self.device = torch.device("cpu")
            self._model = None
            self._transform = None
            self._text_features.clear()
            self._labels.clear()
            return self.predict(image)
        return ModelPrediction(ranked["anatomy"], (perf_counter() - started) * 1000, ranked["plane"])

    def get_supported_classes(self) -> tuple[str, ...]:
        return tuple(DESCRIPTORS)

    def describe_label(self, label: str) -> LabelDescriptor:
        return DESCRIPTORS[label]

    def describe_plane_label(self, label: str) -> str:
        return PLANES[label]

    def get_model_information(self) -> dict[str, Any]:
        return {
            "name": "FetalCLIP", "architecture": "ViT-L/14 vision-language model (zero-shot prompts)",
            "weights": "Official 1.71 GB checkpoint and published prompt sets", "license": "CC BY-NC 4.0 — non-commercial use",
            "input": "RGB, black square padding, OpenCLIP 224×224 transform", "device": self.device.type,
            "supported_classes": list(DESCRIPTORS),
            "limitations": ["Prompt-based scores depend on the candidate labels; no reliable unknown class is available.",
                            "Brain subplane results are relative to three candidate prompts and are not a plane-quality assessment.",
                            "The 55% POC threshold is uncalibrated; even a high score can be wrong.",
                            "Checkpoint and prompts are CC BY-NC 4.0; commercial use requires separate rights."],
        }
