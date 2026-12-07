#!/usr/bin/env python3
"""Fetch FetalCLIP's non-commercial research checkpoint and official prompts."""

import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_SHA256 = "90916caa408baf9374ee3f8c1533463331a4ace37a13e61385e782905b35c310"
ASSETS = {
    "FetalCLIP_weights.pt": ("https://huggingface.co/numansaeed/fetalclip-model/resolve/2c02ad7/FetalCLIP_weights.pt", WEIGHT_SHA256),
    "fetalclip_anatomy_prompts.json": ("https://raw.githubusercontent.com/BioMedIA-MBZUAI/FetalCLIP/main/zero_shot_planes_db/test_five_planes_prompts.json", None),
    "fetalclip_brain_prompts.json": ("https://raw.githubusercontent.com/BioMedIA-MBZUAI/FetalCLIP/main/zero_shot_planes_db/test_brain_subplanes_prompts.json", None),
}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    directory = ROOT / "weights"
    directory.mkdir(exist_ok=True)
    for name, (url, expected) in ASSETS.items():
        destination = directory / name
        if destination.exists():
            if not expected or digest(destination) == expected:
                print(f"Already present: {destination}", flush=True)
                continue
            raise RuntimeError(f"Existing checkpoint has an unexpected SHA-256: {destination}")
        print(f"Downloading {name}...", flush=True)
        fd, temporary_name = tempfile.mkstemp(prefix=".fetalclip-", dir=directory)
        try:
            with os.fdopen(fd, "wb") as output, urlopen(Request(url, headers={"User-Agent": "FetalUltrasoundPOC/1.0"}), timeout=120) as response:
                while block := response.read(1024 * 1024):
                    output.write(block)
            temporary = Path(temporary_name)
            if expected and digest(temporary) != expected:
                raise RuntimeError(f"SHA-256 verification failed for {name}.")
            if temporary.stat().st_size == 0:
                raise RuntimeError(f"Empty download: {name}")
            temporary.replace(destination)
            print(f"Saved {destination}", flush=True)
        finally:
            Path(temporary_name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
