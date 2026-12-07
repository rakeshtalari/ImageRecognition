#!/usr/bin/env python3
"""Smoke-test the real Streamlit comparison on one local reference image."""

from pathlib import Path
import sys
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=360).run()
    app.radio[0].set_value("Reference sample").run()
    print("Running all selected models on the same reference image...", flush=True)
    app.button[1].click().run(timeout=360)
    errors = [str(error.value) for error in app.error]
    exceptions = [str(error.value) for error in app.exception]
    metrics = [(metric.label, metric.value) for metric in app.metric]
    print("Errors:", errors, flush=True)
    print("Exceptions:", exceptions, flush=True)
    print("Results:", metrics, flush=True)
    if errors or exceptions or len(metrics) != 12:
        raise SystemExit("Comparison UI smoke test failed.")


if __name__ == "__main__":
    main()
