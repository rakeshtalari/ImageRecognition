#!/usr/bin/env python3
"""Smoke-test local Qwen inference on the SonoNet abdomen reference image."""

import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.classifiers.qwen_vl import QwenVLClassifier
from services.image_loader import load_image_from_path
from services.inference_service import InferenceService


def main():
    classifier = QwenVLClassifier()
    print(f"Loading Qwen on {classifier.device}...", flush=True)
    start = perf_counter()
    result = InferenceService().analyze(classifier, load_image_from_path(ROOT / "samples" / "ABDOMINAL.png"))
    print(f"Total elapsed: {perf_counter() - start:.1f}s", flush=True)
    print(f"Model: {result.model}; device: {result.device}; anatomy: {result.anatomy or 'unknown'}; plane: {result.standard_plane or 'unknown'}", flush=True)
    print("A single sample tests the pipeline, not model accuracy.", flush=True)


if __name__ == "__main__":
    main()
