#!/usr/bin/env python3
"""Download the gated, quantized MedGemma 2 LiteRT-LM model after user consent."""

from pathlib import Path
from huggingface_hub import get_token, hf_hub_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

ROOT = Path(__file__).resolve().parents[1]
REPO = "litert-community/medgemma-2-e4b-it-litert-lm"
FILENAME = "medgemma-2-e4b-it.litertlm"


def main():
    if not get_token():
        raise SystemExit("No Hugging Face login found. Run `./.venv/bin/huggingface-cli login` after accepting conditions at https://huggingface.co/" + REPO)
    print("Downloading the quantized MedGemma 2 bundle (approximately 4.7 GB)...", flush=True)
    try:
        path = hf_hub_download(repo_id=REPO, filename=FILENAME, local_dir=ROOT / "weights" / "medgemma2")
    except (GatedRepoError, HfHubHTTPError) as exc:
        raise SystemExit("Download failed. Check that your account accepted the gated model conditions at https://huggingface.co/" + REPO + ".") from exc
    print(f"Model saved to {path}. Inference runs locally.", flush=True)


if __name__ == "__main__":
    main()
