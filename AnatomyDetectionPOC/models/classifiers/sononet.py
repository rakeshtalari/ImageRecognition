"""Local PyTorch implementation of the official SonoNet-16 inference graph.

The upstream project published the original architecture and pretrained weights
as Theano/Lasagne ``.npz`` files under Apache-2.0.  This module implements the
same fully-convolutional graph in modern PyTorch and converts the *official*
local ``SonoNet16.npz`` checkpoint at load time; no third-party converted
checkpoint or cloud inference is used.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from models.base_classifier import (
    BaseClassifier,
    ClassPrediction,
    LabelDescriptor,
    ModelAssetsMissingError,
    ModelPrediction,
)

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - exercised by setup failures, not unit tests
    raise ImportError(
        "PyTorch is required. Activate .venv and run `python -m pip install -r requirements.txt`."
    ) from exc


# Exact output ordering from the upstream example.py.  These are joint
# anatomy/standard-view labels, rather than independent anatomy and plane heads.
SONONET_LABELS: tuple[str, ...] = (
    "3VV",
    "4CH",
    "Abdominal",
    "Background",
    "Brain (Cb.)",
    "Brain (Tv.)",
    "Femur",
    "Kidneys",
    "Lips",
    "LVOT",
    "Profile",
    "RVOT",
    "Spine (cor.)",
    "Spine (sag.)",
)


SONONET_DESCRIPTORS: dict[str, LabelDescriptor] = {
    "3VV": LabelDescriptor("Three-vessel view (3VV)", "Fetal Heart", "Three-vessel view"),
    "4CH": LabelDescriptor("Four-chamber view (4CH)", "Fetal Heart", "Four-chamber view"),
    "Abdominal": LabelDescriptor("Standard abdominal view", "Fetal Abdomen", "Standard abdominal plane"),
    "Background": LabelDescriptor("Background / other view", None, None, supported=False),
    "Brain (Cb.)": LabelDescriptor(
        "Transcerebellar brain view", "Fetal Cerebellum", "Transcerebellar"
    ),
    "Brain (Tv.)": LabelDescriptor("Transventricular brain view", "Fetal Head", "Transventricular"),
    "Femur": LabelDescriptor("Femur view", "Fetal Femur", "Femur plane"),
    "Kidneys": LabelDescriptor("Renal view", "Fetal Kidneys", "Renal plane"),
    "Lips": LabelDescriptor("Lips view", "Fetal Face", "Lips view"),
    "LVOT": LabelDescriptor("Left-ventricular outflow tract (LVOT)", "Fetal Heart", "LVOT"),
    "Profile": LabelDescriptor("Fetal profile view", "Fetal Face", "Profile view"),
    "RVOT": LabelDescriptor("Right-ventricular outflow tract (RVOT)", "Fetal Heart", "RVOT"),
    "Spine (cor.)": LabelDescriptor("Coronal spine view", "Fetal Spine", "Coronal spine"),
    "Spine (sag.)": LabelDescriptor("Sagittal spine view", "Fetal Spine", "Sagittal spine"),
}


class _SonoNet(nn.Module):
    """SonoNet's VGG-like feature extractor plus 1x1 classification head."""

    _FEATURE_CONFIGURATION = (
        16,
        16,
        "M",
        32,
        32,
        "M",
        64,
        64,
        64,
        "M",
        128,
        128,
        128,
        "M",
        128,
        128,
        128,
    )

    def __init__(self, num_labels: int) -> None:
        super().__init__()
        self.features = self._make_feature_layers(self._FEATURE_CONFIGURATION)
        self.adaption = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64, eps=1e-4),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_labels, kernel_size=1, bias=False),
            nn.BatchNorm2d(num_labels, eps=1e-4),
        )

    @staticmethod
    def _conv_layer(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, eps=1e-4),
            nn.ReLU(inplace=True),
        )

    @classmethod
    def _make_feature_layers(cls, configuration: tuple[int | str, ...]) -> nn.Sequential:
        layers: list[nn.Module] = []
        convolution_block: list[nn.Module] = []
        in_channels = 1
        for item in configuration:
            if item == "M":
                convolution_block.append(nn.MaxPool2d(2))
                layers.append(nn.Sequential(*convolution_block))
                convolution_block = []
            else:
                convolution_block.append(cls._conv_layer(in_channels, int(item)))
                in_channels = int(item)
        layers.append(nn.Sequential(*convolution_block))
        return nn.Sequential(*layers)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.features(value)
        value = self.adaption(value)
        value = F.avg_pool2d(value, value.shape[2:]).flatten(1)
        return F.softmax(value, dim=1)


class SonoNet16Classifier(BaseClassifier):
    """Official SonoNet-16 weights with MPS-first, CPU-fallback local inference."""

    model_id = "sononet16"
    model_name = "SonoNet-16"
    input_height = 224
    input_width = 288
    # This is a POC review threshold, not a calibrated clinical confidence threshold.
    low_score_threshold = 0.55
    upstream_weights_url = (
        "https://raw.githubusercontent.com/baumgach/SonoNet-weights/master/SonoNet16.npz"
    )

    def __init__(self, weights_path: Path | None = None) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.weights_path = weights_path or project_root / "weights" / "SonoNet16.npz"
        self.device = self._select_device()
        self._model: _SonoNet | None = None

    @staticmethod
    def _select_device() -> torch.device:
        if torch.backends.mps.is_built() and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @property
    def device_name(self) -> str:
        return self.device.type

    @staticmethod
    def _ordered_lasagne_values(weights_path: Path) -> list[np.ndarray]:
        """Put a Lasagne checkpoint's per-layer values in PyTorch state order."""

        with np.load(weights_path, allow_pickle=False) as archive:
            raw_values = [archive[f"arr_{index}"] for index in range(len(archive.files))]
        order_per_conv_and_batch_norm = (0, 2, 1, 3, 4)
        ordered = [
            raw_values[5 * (index // 5) + order_per_conv_and_batch_norm[index % 5]]
            for index in range(len(raw_values))
        ]
        # Lasagne stores inverse standard deviation while PyTorch stores running variance.
        ordered[4::5] = [np.power(value, -2) - 1e-4 for value in ordered[4::5]]
        return ordered

    @classmethod
    def _convert_official_weights(cls, weights_path: Path, model: _SonoNet) -> OrderedDict[str, torch.Tensor]:
        ordered_values = cls._ordered_lasagne_values(weights_path)
        converted: OrderedDict[str, torch.Tensor] = OrderedDict()
        source_index = 0
        for name, destination_value in model.state_dict().items():
            if name.endswith("num_batches_tracked"):
                converted[name] = torch.zeros_like(destination_value)
                continue
            source_value = ordered_values[source_index]
            source_index += 1
            if tuple(destination_value.shape) != tuple(source_value.shape):
                raise ValueError(
                    f"Official SonoNet16 checkpoint is incompatible at {name}: "
                    f"expected {tuple(destination_value.shape)}, got {tuple(source_value.shape)}."
                )
            converted[name] = torch.from_numpy(source_value.copy())
        if source_index != len(ordered_values):
            raise ValueError("Official SonoNet16 checkpoint has unconsumed parameter arrays.")
        return converted

    def load_model(self) -> None:
        if self._model is not None:
            return
        if not self.weights_path.is_file():
            raise ModelAssetsMissingError(
                f"SonoNet-16 weights were not found at {self.weights_path}. "
                "Run `.venv/bin/python scripts/download_sononet_assets.py --weights` first."
            )
        model = _SonoNet(num_labels=len(SONONET_LABELS))
        model.load_state_dict(self._convert_official_weights(self.weights_path, model), strict=True)
        self._model = model.to(self.device).eval()

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Grayscale, resize and per-image z-score normalize as the upstream example does."""

        grayscale = image.convert("L")
        # The official 975×735 reference frames include a fixed border containing
        # scanner/vendor overlays.  Reproduce the upstream crop *only* for that
        # exact frame geometry. Applying it to arbitrary uploads would discard
        # unknown anatomy, so all other image geometries are resize-only.
        if grayscale.size == (975, 735):
            grayscale = grayscale.crop((81, 115, 874, 734))
        resized = grayscale.resize((self.input_width, self.input_height), Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32)
        standard_deviation = float(pixels.std())
        if standard_deviation < 1e-6:
            raise ValueError("The image has no usable intensity variation for SonoNet preprocessing.")
        # The factor of 255 reproduces the original weight release's preprocessing.
        normalized = 255.0 * (pixels - float(pixels.mean())) / standard_deviation
        return torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(self.device)

    def predict(self, image: Image.Image) -> ModelPrediction:
        self.load_model()
        assert self._model is not None
        tensor = self.preprocess(image)
        # MPS operations execute asynchronously; synchronize so latency represents completed inference.
        if self.device.type == "mps":
            torch.mps.synchronize()
        started_at = perf_counter()
        with torch.inference_mode():
            scores = self._model(tensor)[0].detach().to("cpu")
        if self.device.type == "mps":
            torch.mps.synchronize()
        inference_time_ms = (perf_counter() - started_at) * 1000
        ranked_indices = torch.argsort(scores, descending=True)[:3].tolist()
        top_predictions = tuple(
            ClassPrediction(label=SONONET_LABELS[index], score=float(scores[index]))
            for index in ranked_indices
        )
        return ModelPrediction(top_predictions=top_predictions, inference_time_ms=inference_time_ms)

    def get_supported_classes(self) -> tuple[str, ...]:
        return SONONET_LABELS

    def describe_label(self, label: str) -> LabelDescriptor:
        try:
            return SONONET_DESCRIPTORS[label]
        except KeyError as exc:
            raise ValueError(f"Unknown SonoNet output label: {label}") from exc

    def get_model_information(self) -> dict[str, Any]:
        return {
            "name": self.model_name,
            "architecture": "VGG-like fully convolutional CNN, width 16",
            "year": 2016,
            "weights": "Official SonoNet16.npz; downloaded on demand and stored locally",
            "weights_url": self.upstream_weights_url,
            "license": "Apache-2.0 (upstream weights repository)",
            "input": "1 × 224 × 288 grayscale tensor; per-image z-score × 255",
            "device": self.device_name,
            "supports_standard_planes": True,
            "supported_classes": list(SONONET_LABELS),
            "limitations": [
                "This joint classifier has no independent anatomy and plane heads.",
                "It does not include a transthalamic class.",
                "Scores are model softmax outputs, not clinically calibrated confidence values.",
                "Not validated for diagnosis, measurement, or clinical use.",
            ],
        }
