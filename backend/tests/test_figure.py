"""The Figure preset, with a stand-in for the shape model."""

import sys
from io import BytesIO

import numpy as np
import pytest
import trimesh

from model3d import figure
from model3d.hunyuan import WEIGHTS_FILES, Hunyuan
from model3d.worker import process_job
from conftest import FakeEngine, photo, submit


@pytest.fixture
def installed(settings, tmp_path, monkeypatch):
    """Files where setup would put them, and a script in place of the model run."""

    def install(body: str) -> None:
        engine = Hunyuan(settings)
        (engine.code / "hy3dgen" / "shapegen").mkdir(parents=True)
        (engine.code / "hy3dgen" / "shapegen" / "pipelines.py").write_text("")
        engine.weights.mkdir(parents=True)
        for name in WEIGHTS_FILES:
            (engine.weights / name).write_bytes(b"stand-in")
        script = tmp_path / "shape.py"
        script.write_text("import shutil, sys\n" + body)
        monkeypatch.setattr(Hunyuan, "packages", ())
        monkeypatch.setattr(
            Hunyuan, "command", lambda self, image, output, seed: [sys.executable, str(script), str(output)]
        )

    return install


def ball(path) -> int:
    """A finer, taller shape than the coarse coloured box, as a raw PLY. Returns its triangles."""
    mesh = trimesh.creation.icosphere(subdivisions=5)
    mesh.apply_scale((0.5, 1.0, 0.4))
    mesh.export(path)
    return len(mesh.faces)


def test_figure_is_refused_until_it_is_installed(client):
    answer = submit(client, photo(fmt="PNG", transparent=True), preset="figure")

    assert answer.status_code == 422 and "--figure" in answer.json()["detail"]
    assert client.get("/api/health").json()["figure"] is False


def test_colours_are_copied_from_the_coarser_model():
    coarse = trimesh.creation.box(extents=(2, 2, 2)).subdivide().subdivide()
    red_on_top = np.where(coarse.vertices[:, 1:2] > 0, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)).astype(np.float32)
    points = np.array([[0, 5, 0], [0, -5, 0]], np.float32)  # another scale: matched box to box

    colors = figure.copy_colors(points, np.asarray(coarse.vertices), red_on_top)

    assert colors[0, 0] > 0.7 and colors[1, 2] > 0.7


def test_figure_job(client, settings, store, tmp_path, installed):
    triangles = ball(tmp_path / "ball.ply")
    installed(f"shutil.copy({str(tmp_path / 'ball.ply')!r}, sys.argv[1])")
    assert client.get("/api/health").json()["figure"] is True
    job_id = submit(client, photo(fmt="PNG", transparent=True), preset="figure").json()["id"]

    process_job(store, FakeEngine(), store.claim_next())

    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["state"] == "ready", job["error"]
    assert job["preset_used"] == "figure" and job["triangles"] == triangles
    assert {"shaping_figure", "colouring"} <= set(job["stats"]["seconds"])
    served = client.get(f"/api/jobs/{job_id}/model").content
    mesh = next(iter(trimesh.load(BytesIO(served), file_type="glb").geometry.values()))
    assert mesh.extents[1] > mesh.extents[0]  # the shape model's shape, not the coarse box
    assert not (settings.job_dir(job_id) / "figure.ply").exists()


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("sys.exit('torch.OutOfMemoryError: CUDA out of memory')", "ran out of memory"),
        ("sys.exit('something broke')", "hunyuan.log"),
    ],
)
def test_figure_failure_is_explained(client, store, installed, body, message):
    installed(body)
    job_id = submit(client, photo(fmt="PNG", transparent=True), preset="figure").json()["id"]

    process_job(store, FakeEngine(), store.claim_next())

    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["state"] == "failed" and message in job["error"]
