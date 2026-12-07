"""Small benchmarking primitive reusable when additional models are integrated."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from PIL import Image

from models.base_classifier import BaseClassifier, ModelPrediction


@dataclass(frozen=True)
class BenchmarkResult:
    model_id: str
    load_time_ms: float
    warm_inference_time_ms: float
    reported_model_inference_ms: float


class BenchmarkService:
    """Separate model load + warm-up from a normal inference timing measurement."""

    def benchmark_one(self, classifier: BaseClassifier, image: Image.Image) -> BenchmarkResult:
        load_started = perf_counter()
        classifier.load_model()
        load_time_ms = (perf_counter() - load_started) * 1000
        # First prediction warms Metal/CPU runtime and is intentionally not reported as steady-state.
        classifier.predict(image)
        infer_started = perf_counter()
        prediction: ModelPrediction = classifier.predict(image)
        warm_inference_time_ms = (perf_counter() - infer_started) * 1000
        return BenchmarkResult(
            model_id=classifier.model_id,
            load_time_ms=load_time_ms,
            warm_inference_time_ms=warm_inference_time_ms,
            reported_model_inference_ms=prediction.inference_time_ms,
        )
