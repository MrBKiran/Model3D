"""Paths and limits. Every path can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000
MAX_PENDING_JOBS = 10
FOREGROUND_RATIO = 0.85


@dataclass(frozen=True)
class Preset:
    name: str
    resolution: int  # marching-cubes grid
    chunk: int  # points the decoder evaluates at once


# Starting points from the build notes. They are not benchmarks of any machine.
PRESETS = {
    "draft": Preset("draft", 192, 2048),
    "standard": Preset("standard", 256, 4096),
}
# "full" and "figure" use other models (see trellis.py and hunyuan.py), so no marching-cubes settings.
FULL_3D = "full"
FIGURE = "figure"


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default).expanduser().resolve()


def _list(name: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in os.environ.get(name, "").split(",") if v.strip())


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: _path("MODEL3D_DATA_DIR", REPO_ROOT / "data"))
    weights_dir: Path = field(default_factory=lambda: _path("MODEL3D_WEIGHTS_DIR", REPO_ROOT / "weights"))
    vendor_dir: Path = field(default_factory=lambda: _path("MODEL3D_VENDOR_DIR", REPO_ROOT / "vendor" / "TripoSR"))
    trellis_dir: Path = field(default_factory=lambda: _path("MODEL3D_TRELLIS_DIR", REPO_ROOT / "vendor" / "trellis2"))
    hunyuan_dir: Path = field(default_factory=lambda: _path("MODEL3D_HUNYUAN_DIR", REPO_ROOT / "vendor" / "hunyuan"))
    frontend_dist: Path = field(default_factory=lambda: _path("MODEL3D_FRONTEND_DIST", REPO_ROOT / "frontend" / "dist"))
    # "" means: use the CUDA GPU and report "setup required" if there is none.
    # "cpu" is an explicit opt-in for testing; it is many times slower.
    device: str = field(default_factory=lambda: os.environ.get("MODEL3D_DEVICE", ""))
    allowed_hosts: tuple[str, ...] = field(default_factory=lambda: _list("MODEL3D_ALLOWED_HOSTS"))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "studio.sqlite3"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id


def apply_cache_env(settings: Settings) -> None:
    """Keep every downloaded model inside the weights folder, so it works offline."""
    os.environ.setdefault("HF_HOME", str(settings.weights_dir / "hf"))
    os.environ.setdefault("U2NET_HOME", str(settings.weights_dir / "rembg"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
