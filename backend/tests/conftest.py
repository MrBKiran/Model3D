"""Automated tests use a stand-in engine that returns a box. They never run TripoSR."""

import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model3d.api import create_app  # noqa: E402
from model3d.config import Settings  # noqa: E402
from model3d.db import Store  # noqa: E402
from model3d.engine import OutOfMemory  # noqa: E402


class FakeEngine:
    name = "test-box"

    def __init__(self, oom_presets=()):
        self.oom_presets = set(oom_presets)
        self.seen: list[Image.Image] = []

    def reset_peak_memory(self):
        pass

    def peak_memory_mb(self):
        return None

    def release(self):
        pass

    def offload(self):
        pass

    def restore(self):
        pass

    def reconstruct(self, image):
        self.seen.append(image)
        return image

    def extract(self, codes, preset):
        if preset.name in self.oom_presets:
            raise OutOfMemory("fake")
        box = trimesh.creation.box(extents=(1, 0.6, 0.4)).subdivide()
        mean = np.asarray(codes, dtype=np.float32).reshape(-1, 3).mean(axis=0) / 255
        colors = np.tile(mean, (len(box.vertices), 1))
        return box.vertices.astype(np.float32), box.faces.astype(np.uint32), colors


def photo(color=(200, 40, 40), size=(96, 72), fmt="JPEG", transparent=False) -> bytes:
    image = Image.new("RGBA" if transparent else "RGB", size, (0, 0, 0, 0) if transparent else (245, 245, 245))
    ImageDraw.Draw(image).rectangle((20, 18, 70, 55), fill=color)
    out = BytesIO()
    image.save(out, "PNG" if transparent else fmt)
    return out.getvalue()


@pytest.fixture
def settings(tmp_path):
    return Settings(
        data_dir=tmp_path / "data",
        weights_dir=tmp_path / "weights",
        vendor_dir=tmp_path / "vendor",
        trellis_dir=tmp_path / "trellis",
        hunyuan_dir=tmp_path / "hunyuan",
        frontend_dist=tmp_path / "no-frontend",
    )


@pytest.fixture
def store(settings):
    return Store(settings)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings), base_url="http://localhost") as test_client:
        yield test_client


def submit(client, data=None, key="key-000001", **form):
    return client.post(
        "/api/jobs",
        files={"image": ("toy truck.jpg", data or photo(), "image/jpeg")},
        data={"request_key": key, "remove_background": "false", **form},
    )
