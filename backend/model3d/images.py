"""Upload validation and the image preparation TripoSR expects."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import FOREGROUND_RATIO, MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALPHA_FLOOR = 12  # ignore faint halos when finding the subject's bounds


class UploadError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def decode_upload(data: bytes) -> Image.Image:
    """Decode an untrusted upload into an upright RGB/RGBA image with no metadata."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError(413, "That file is over 10 MB.")
    try:
        with Image.open(BytesIO(data)) as probe:
            fmt, (width, height) = probe.format, probe.size
        if fmt not in ALLOWED_FORMATS:
            raise UploadError(415, "Use a JPEG, PNG or WebP image.")
        if width * height > MAX_IMAGE_PIXELS:
            raise UploadError(413, "That image is over 24 megapixels.")
        with Image.open(BytesIO(data)) as raw:
            image = ImageOps.exif_transpose(raw)
            image.load()
            transparent = "A" in image.getbands() or "transparency" in image.info
            image = image.convert("RGBA" if transparent else "RGB")
    except UploadError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise UploadError(400, "That file is not a readable image.") from None
    image.info.clear()
    return image


def has_transparency(image: Image.Image) -> bool:
    """True when the upload already looks isolated, so background removal must not run again."""
    if image.mode != "RGBA":
        return False
    alpha = np.asarray(image.getchannel("A"))
    return bool((alpha < 250).mean() > 0.01)


def frame_on_grey(image: Image.Image, ratio: float = FOREGROUND_RATIO) -> Image.Image:
    """Crop to the subject, centre it at `ratio` of a square, and composite onto mid grey."""
    rgba = np.asarray(image.convert("RGBA"))
    if has_transparency(image):
        ys, xs = np.where(rgba[..., 3] > ALPHA_FLOOR)
        if len(ys) == 0:
            raise ValueError("No subject was found in the image.")
        rgba = rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        size = max(1, int(round(max(rgba.shape[:2]) / ratio)))
    else:
        size = max(rgba.shape[:2])
    height, width = rgba.shape[:2]
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    top, left = (size - height) // 2, (size - width) // 2
    canvas[top : top + height, left : left + width] = rgba
    alpha = canvas[..., 3:4].astype(np.float32) / 255.0
    rgb = canvas[..., :3].astype(np.float32) * alpha + 127.5 * (1.0 - alpha)
    return Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8), "RGB")
