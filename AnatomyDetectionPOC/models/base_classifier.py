"""Shared contracts for local ultrasound classifiers.

The UI and services talk only to these small dataclasses.  A later model can use
different tensors, prompts, or model files without changing app.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from PIL import Image


class ModelAssetsMissingError(RuntimeError):
    """Raised when a model implementation is present but its local weights are not."""


@dataclass(frozen=True)
class ClassPrediction:
    """One model-output class and its normalized model score."""

    label: str
    score: float | None


@dataclass(frozen=True)
class LabelDescriptor:
    """Clinical-facing meaning of a model-output label.

    ``supported=False`` is used for explicit background / out-of-scope classes.
    """

    display_label: str
    anatomy: str | None
    standard_plane: str | None
    supported: bool = True


@dataclass(frozen=True)
class ModelPrediction:
    """Model-neutral raw prediction, before safety and measurement rules are applied."""

    top_predictions: tuple[ClassPrediction, ...]
    inference_time_ms: float
    plane_predictions: tuple[ClassPrediction, ...] = ()
    generated_plane: str | None = None


class BaseClassifier(ABC):
    """Interface implemented by every classifier in the registry."""

    model_id: str
    low_score_threshold: float = 0.55

    def describe_plane_label(self, label: str) -> str:
        """Map a separately predicted plane label to its display name."""
        return label

    @abstractmethod
    def load_model(self) -> None:
        """Load local model assets into memory.  This should be safe to call twice."""

    @abstractmethod
    def preprocess(self, image: Image.Image) -> Any:
        """Turn an uploaded image into the model's expected input tensor/object."""

    @abstractmethod
    def predict(self, image: Image.Image) -> ModelPrediction:
        """Run one local inference and return normalized top predictions."""

    @abstractmethod
    def get_supported_classes(self) -> tuple[str, ...]:
        """Return exact model-output class names, not a marketing summary."""

    @abstractmethod
    def get_model_information(self) -> dict[str, Any]:
        """Return provenance, scope, input and licensing information for the UI."""

    @abstractmethod
    def describe_label(self, label: str) -> LabelDescriptor:
        """Map a raw label to anatomy/plane semantics without inventing a plane."""
