"""Background removal with rembg (U^2-Net) on the CPU, to leave GPU memory for TripoSR."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO

from PIL import Image

from .config import Settings, apply_cache_env

MODEL_NAME = "u2net"


class CutoutUnavailable(Exception):
    pass


def model_downloaded(settings: Settings) -> bool:
    """rembg chooses the sub-folder, so look anywhere under its home."""
    return next((settings.weights_dir / "rembg").rglob(f"{MODEL_NAME}.onnx"), None) is not None


@lru_cache(maxsize=1)
def _session():
    settings = Settings()
    apply_cache_env(settings)
    if not model_downloaded(settings):
        raise CutoutUnavailable("The background-removal model is missing. Run `python scripts/install.py`.")
    from rembg import new_session

    return new_session(MODEL_NAME, providers=["CPUExecutionProvider"])


def remove_background(image: Image.Image) -> Image.Image:
    session = _session()
    from rembg import remove

    return remove(image.convert("RGB"), session=session).convert("RGBA")


def cutout_png(png: bytes) -> bytes:
    """Runs in a child process of the web server: PNG in, PNG with transparency out."""
    with Image.open(BytesIO(png)) as image:
        result = remove_background(image)
    out = BytesIO()
    result.save(out, "PNG")
    return out.getvalue()
