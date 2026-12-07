#!/usr/bin/env python3
"""Download Qwen's official Apache-2.0 Qwen3-VL-2B checkpoint locally."""

from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "8964489"


def main():
    destination = ROOT / "weights" / "qwen3-vl-2b"
    print(f"Downloading {MODEL} (about 4.3 GB) to {destination}", flush=True)
    snapshot_download(
        repo_id=MODEL, revision=REVISION, local_dir=destination,
        allow_patterns=["*.json", "*.txt", "*.safetensors"],
    )
    print("Download complete. Inference uses local files only.", flush=True)


if __name__ == "__main__":
    main()
