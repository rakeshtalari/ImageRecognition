"""Local MedGemma 2 LiteRT-LM adapter for experimental image classification.

Model: https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm
Google Health AI Developer Foundations terms apply to the model weights.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

from PIL import Image

from models.base_classifier import BaseClassifier, ClassPrediction, LabelDescriptor, ModelAssetsMissingError, ModelPrediction
from models.classifiers.qwen_vl import LABELS, PROMPT, parse_response


class MedGemmaClassifier(BaseClassifier):
    """MedGemma generates a single text label; it supplies no class scores."""

    model_id = "medgemma2_e4b"

    def __init__(self, weights_path: Path | None = None) -> None:
        self.weights_path = weights_path or Path(__file__).resolve().parents[2] / "weights" / "medgemma2" / "medgemma-2-e4b-it.litertlm"
        self.device = "not loaded"
        self._runtime = None

    def load_model(self) -> None:
        if not self.weights_path.is_file():
            raise ModelAssetsMissingError(
                "MedGemma weights are not installed. Accept the conditions at "
                "https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm, "
                "sign in with `./.venv/bin/huggingface-cli login`, then run "
                "`./.venv/bin/python scripts/download_medgemma_assets.py`. "
                "The quantized model is about 4.7 GB; Google recommends 12 GB total RAM."
            )
        try:
            import litert_lm
        except ImportError as exc:
            raise ModelAssetsMissingError("MedGemma runtime missing. Run `./.venv/bin/python -m pip install -r requirements.txt`.") from exc
        self._runtime = litert_lm

    def preprocess(self, image: Image.Image) -> bytes:
        """Keep the user image in memory; do not create a temporary image file."""
        output = BytesIO()
        image.convert("RGB").save(output, format="PNG")
        return output.getvalue()

    def _generate(self, image_bytes: bytes, backend_name: str) -> str:
        runtime = self._runtime
        backend = runtime.Backend.GPU() if backend_name == "gpu" else runtime.Backend.CPU()
        # The engine is released after each inference so another model can use
        # this 8 GB machine. Image bytes remain local and in memory.
        with runtime.Engine(str(self.weights_path), backend=backend, vision_backend=backend,
                            audio_backend=runtime.Backend.CPU(), max_num_tokens=1024) as engine:
            with engine.create_conversation(max_output_tokens=64) as conversation:
                result = conversation.send_message(
                    runtime.Contents.of(runtime.Content.ImageBytes(image_bytes), PROMPT)
                )
        return "".join(item.get("text", "") for item in result.get("content", []) if item.get("type") == "text")

    def predict(self, image: Image.Image) -> ModelPrediction:
        self.load_model()
        image_bytes = self.preprocess(image)
        start = perf_counter()
        try:
            output = self._generate(image_bytes, "gpu")
            self.device = "gpu (LiteRT-LM)"
        except (RuntimeError, OSError):
            # Retry on the CPU if the GPU backend is unavailable on the host.
            output = self._generate(image_bytes, "cpu")
            self.device = "cpu (LiteRT-LM)"
        anatomy, plane = parse_response(output)
        return ModelPrediction((ClassPrediction(anatomy, None),), (perf_counter() - start) * 1000, generated_plane=plane)

    def get_supported_classes(self) -> tuple[str, ...]:
        return tuple(LABELS)

    def describe_label(self, label: str) -> LabelDescriptor:
        return LABELS[label]

    def get_model_information(self) -> dict[str, Any]:
        return {
            "name": "MedGemma 2 E4B (LiteRT-LM)",
            "architecture": "Medical vision-language model, mixed-precision quantized",
            "weights": "Gated official LiteRT-LM bundle, approximately 4.7 GB",
            "license": "Google Health AI Developer Foundations terms",
            "input": "RGB image and constrained text prompt", "device": self.device,
            "supported_classes": list(LABELS),
            "limitations": ["Not validated for fetal ultrasound anatomy or standard-plane classification.",
                            "Generated text can be wrong; there is no calibrated score or top-three ranking.",
                            "Inference time includes loading the model; the engine is released after each run to conserve memory.",
                            "These are prompt choices, not validated model classes.",
                            "Google recommends at least 12 GB total memory for shared-memory devices; this Mac has 8 GB.",
                            "Model weights require acceptance of Google's Health AI Developer Foundations terms."],
        }
