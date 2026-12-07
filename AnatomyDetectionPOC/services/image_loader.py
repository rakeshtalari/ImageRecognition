"""PNG/JPEG input validation and decoding.  DICOM is intentionally out of scope for this POC."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError


SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg"}


def load_image_from_bytes(contents: bytes, filename: str) -> Image.Image:
    """Decode a supported upload and return a detached PIL image.

    ``verify`` checks the file structure before the second open decodes pixels.
    This prevents a corrupt image from becoming a later model error.
    """

    if Path(filename).suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError("Only PNG and JPEG images are supported in this POC. DICOM is planned later.")
    try:
        with Image.open(BytesIO(contents)) as verification_image:
            verification_image.verify()
        with Image.open(BytesIO(contents)) as decoded_image:
            decoded_image.load()
            return decoded_image.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a readable PNG or JPEG image.") from exc


def available_sample_paths(samples_directory: Path) -> list[Path]:
    """Return locally installed sample files, without downloading anything in the UI."""

    if not samples_directory.is_dir():
        return []
    return sorted(
        path
        for path in samples_directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def load_image_from_path(path: Path) -> Image.Image:
    return load_image_from_bytes(path.read_bytes(), path.name)
