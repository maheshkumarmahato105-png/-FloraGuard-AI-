"""Stage 1 memory, image decoding, EXIF, transparency, and bounded-resolution tests."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings
from backend.app.core.exceptions import ImageValidationError, PayloadTooLargeError
from backend.app.services.leaf_validation_service import LeafValidationService
from backend.app.utils.image_validation import validate_and_decode_bytes


_SAMPLE_LEAF = PROJECT_ROOT / "frontend" / "public" / "assets" / "images" / "tomato_early_blight.png"


def _encode_leaf(size=(384, 384), fmt="JPEG", mode="RGB", exif_orientation: int | None = None) -> bytes:
    w, h = size
    with Image.open(_SAMPLE_LEAF) as base:
        resized = base.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)

    if mode == "RGBA":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = np.asarray(resized, dtype=np.uint8)
        mask = ((xx - w / 2) ** 2) / ((w * 0.42) ** 2) + ((yy - h / 2) ** 2) / ((h * 0.44) ** 2) <= 1.0
        rgba[mask, 3] = 255
        img = Image.fromarray(rgba, mode="RGBA")
    else:
        img = resized

    buf = BytesIO()
    if exif_orientation is not None and fmt == "JPEG":
        exif = img.getexif()
        exif[274] = exif_orientation
        img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("size,fmt,mime", [
    ((224, 224), "JPEG", "image/jpeg"),
    ((384, 384), "JPEG", "image/jpeg"),
    ((512, 512), "JPEG", "image/jpeg"),
    ((1024, 1024), "JPEG", "image/jpeg"),
    ((1024, 1024), "PNG", "image/png"),
    ((4000, 3000), "JPEG", "image/jpeg"),
])
def test_bounded_decode_and_leaf_validation_across_resolutions(tmp_path: Path, size, fmt, mime):
    cfg = Settings(
        results_dir=tmp_path / "r",
        temp_upload_dir=tmp_path / "t",
        max_decode_dimension=768,
    )
    raw = _encode_leaf(size=size, fmt=fmt)
    dec = validate_and_decode_bytes(raw, cfg, filename=f"leaf.{fmt.lower()}", content_type=mime)

    assert max(dec.width, dec.height) <= 768
    assert dec.rgb_image.mode == "RGB"
    res = LeafValidationService().validate_image(dec.rgb_image)
    assert res.is_valid_leaf is True, res.rejection_reasons


def test_transparent_png_and_exif_rotated_jpeg(tmp_path: Path):
    cfg = Settings(results_dir=tmp_path / "r", temp_upload_dir=tmp_path / "t")

    rgba_raw = _encode_leaf(size=(360, 280), fmt="PNG", mode="RGBA")
    dec_rgba = validate_and_decode_bytes(rgba_raw, cfg, filename="cutout.png", content_type="image/png")
    assert dec_rgba.original_mode == "RGBA"
    assert dec_rgba.rgb_image.mode == "RGB"
    assert LeafValidationService().validate_image(dec_rgba.rgb_image).is_valid_leaf is True

    # EXIF Orientation=6 rotates 320x240 landscape into 240x320 portrait
    exif_raw = _encode_leaf(size=(320, 240), fmt="JPEG", exif_orientation=6)
    dec_exif = validate_and_decode_bytes(exif_raw, cfg, filename="rot.jpg", content_type="image/jpeg")
    assert (dec_exif.width, dec_exif.height) == (240, 320)


def test_corrupt_oversized_and_pixel_bomb_rejection(tmp_path: Path):
    cfg = Settings(
        results_dir=tmp_path / "r",
        temp_upload_dir=tmp_path / "t",
        max_upload_size_bytes=50_000,
        max_image_pixels=1_000_000,
    )
    with pytest.raises(ImageValidationError):
        validate_and_decode_bytes(b"\xff\xd8\xff\xe0corrupt", cfg, filename="bad.jpg", content_type="image/jpeg")

    with pytest.raises(PayloadTooLargeError):
        validate_and_decode_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 60_000, cfg, filename="big.jpg", content_type="image/jpeg")

    # 1200x1200 solid PNG (< 50 KB compressed) exceeds 1,000,000 max_image_pixels bomb guard before pixel load
    bomb_buf = BytesIO()
    Image.new("RGB", (1200, 1200), (0, 128, 0)).save(bomb_buf, format="PNG")
    huge_dim_png = bomb_buf.getvalue()
    assert len(huge_dim_png) < 50_000
    with pytest.raises(ImageValidationError):
        validate_and_decode_bytes(huge_dim_png, cfg, filename="bomb.png", content_type="image/png")
