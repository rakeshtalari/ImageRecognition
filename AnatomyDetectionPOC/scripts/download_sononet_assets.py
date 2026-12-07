#!/usr/bin/env python3
"""Download the small, official SonoNet POC assets into this project.

Nothing downloads implicitly from the Streamlit UI.  The script fetches only
the Apache-2.0 upstream checkpoint and optional upstream reference images, so a
developer can inspect sources and keep inference fully local afterwards.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_URL = "https://raw.githubusercontent.com/baumgach/SonoNet-weights/master/SonoNet16.npz"
REPOSITORY_ARCHIVE_URL = "https://github.com/baumgach/SonoNet-weights/archive/refs/heads/master.zip"


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "AnatomyDetectionPOC/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response, temporary_path.open("wb") as output:
            shutil.copyfileobj(response, output)
        if temporary_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded an empty file from {url}")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def download_weights(force: bool) -> Path:
    destination = PROJECT_ROOT / "weights" / "SonoNet16.npz"
    if destination.exists() and not force:
        print(f"Weights already exist: {destination}")
        return destination
    print("Downloading official SonoNet16.npz (Apache-2.0 upstream asset)…")
    _download(WEIGHTS_URL, destination)
    print(f"Saved {destination} ({destination.stat().st_size / 1_000_000:.1f} MB)")
    return destination


def download_samples(force: bool) -> int:
    """Extract upstream TIFF samples and convert them to UI-supported PNG files."""

    samples_directory = PROJECT_ROOT / "samples"
    samples_directory.mkdir(parents=True, exist_ok=True)
    existing = list(samples_directory.glob("*.png"))
    if existing and not force:
        print(f"Sample images already exist: {samples_directory}")
        return len(existing)

    with tempfile.TemporaryDirectory() as temporary_directory:
        archive_path = Path(temporary_directory) / "sononet-upstream.zip"
        print("Downloading reference images from the official SonoNet repository…")
        _download(REPOSITORY_ARCHIVE_URL, archive_path)
        count = 0
        with zipfile.ZipFile(archive_path) as archive:
            sample_members = [
                member
                for member in archive.namelist()
                if "/example_images/" in member.lower()
                and Path(member).suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
            ]
            if not sample_members:
                raise RuntimeError("The upstream archive did not contain example image files.")
            for member in sample_members:
                output_path = samples_directory / f"{Path(member).stem}.png"
                if output_path.exists() and not force:
                    continue
                with archive.open(member) as image_stream, Image.open(image_stream) as source_image:
                    source_image.convert("RGB").save(output_path, format="PNG")
                count += 1
    print(f"Prepared {count} sample PNG image(s) in {samples_directory}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="download the official SonoNet-16 checkpoint")
    parser.add_argument("--samples", action="store_true", help="download and convert upstream reference images")
    parser.add_argument("--force", action="store_true", help="replace existing downloaded assets")
    arguments = parser.parse_args()
    # No flags means bootstrap the complete demo on purpose.
    download_everything = not arguments.weights and not arguments.samples
    if arguments.weights or download_everything:
        download_weights(arguments.force)
    if arguments.samples or download_everything:
        download_samples(arguments.force)


if __name__ == "__main__":
    main()
