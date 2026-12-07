#!/usr/bin/env python3
"""Validate SonoNet-16 against the official upstream reference images.

This is a wiring check, not a generalization/clinical accuracy benchmark. It
requires assets installed by ``download_sononet_assets.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.classifiers.sononet import SonoNet16Classifier
from services.image_loader import load_image_from_path


EXPECTED_LABELS = {
    "3VV.png": "3VV",
    "4CH.png": "4CH",
    "ABDOMINAL.png": "Abdominal",
    "BRAIN-CB.png": "Brain (Cb.)",
    "BRAIN-TV.png": "Brain (Tv.)",
    "FEMUR.png": "Femur",
    "KIDNEYS.png": "Kidneys",
    "LIPS.png": "Lips",
    "LVOT.png": "LVOT",
    "PROFILE.png": "Profile",
    "RVOT.png": "RVOT",
    "SPINE-CORONAL.png": "Spine (cor.)",
    "SPINE-SAGITTAL.png": "Spine (sag.)",
}


def main() -> None:
    classifier = SonoNet16Classifier()
    failures: list[str] = []
    for filename, expected in EXPECTED_LABELS.items():
        path = PROJECT_ROOT / "samples" / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run scripts/download_sononet_assets.py first.")
        prediction = classifier.predict(load_image_from_path(path)).top_predictions[0]
        state = "OK" if prediction.label == expected else "CHECK"
        print(f"{filename:20} expected={expected:14} got={prediction.label:14} {state}")
        if state != "OK":
            failures.append(filename)
    if failures:
        raise SystemExit(f"SonoNet reference check failed: {', '.join(failures)}")
    print(f"All {len(EXPECTED_LABELS)} official reference samples matched on {classifier.device_name}.")


if __name__ == "__main__":
    main()
