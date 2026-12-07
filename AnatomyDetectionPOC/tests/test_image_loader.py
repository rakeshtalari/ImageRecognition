from io import BytesIO

import pytest
from PIL import Image

from services.image_loader import load_image_from_bytes


@pytest.mark.parametrize(
    ("image_format", "filename"), [("PNG", "scan.png"), ("JPEG", "scan.jpg")]
)
def test_png_and_jpeg_uploads_are_decoded(image_format: str, filename: str) -> None:
    buffer = BytesIO()
    Image.new("RGB", (20, 10), color="white").save(buffer, format=image_format)
    decoded = load_image_from_bytes(buffer.getvalue(), filename)
    assert decoded.size == (20, 10)


def test_dicom_extension_has_an_actionable_poc_error() -> None:
    with pytest.raises(ValueError, match="DICOM is planned later"):
        load_image_from_bytes(b"not a dicom", "scan.dcm")
