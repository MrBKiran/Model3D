"""Full 3D. A small script stands in for trellis-cli; TRELLIS.2 itself is never run here."""

import os
import sys
from io import BytesIO

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from conftest import FakeEngine, photo, submit
from model3d import meshio, texture
from model3d.trellis import MODEL_FILES, Trellis
from model3d.worker import FULL_OOM_MESSAGE, process_job
from test_texture import l_shape, render

needs_scripts = pytest.mark.skipif(os.name == "nt", reason="the stand-in program is a script, not an .exe")


def textured_l_shape(wash: float = 0.0, cell: int = 12, size: int = 1024):
    """The L block with a square of its own in the texture for every triangle."""
    vertices, faces, colors = l_shape()
    loose = vertices[faces].reshape(-1, 3)
    faces_loose = np.arange(len(loose)).reshape(-1, 3)
    columns = size // cell
    assert len(faces) <= columns * columns
    corner = np.array([[2, 2], [cell - 2, 2], [2, cell - 2]])
    uvs = np.zeros((len(loose), 2), dtype=np.float32)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    for index, face in enumerate(faces):
        origin = np.array([index % columns, index // columns]) * cell
        uvs[index * 3 : index * 3 + 3] = (origin + corner) / size
        flat = colors[face].mean(axis=0) * (1 - wash) + 0.5 * wash
        image[origin[1] : origin[1] + cell, origin[0] : origin[0] + cell] = np.round(flat * 255)
    return loose.astype(np.float32), faces_loose, uvs, Image.fromarray(image), vertices, faces, colors


def textured_glb(**options) -> bytes:
    vertices, faces, uvs, image, *_ = textured_l_shape(**options)
    return meshio.write_glb(vertices, faces, np.ones_like(vertices), uvs=uvs, texture=image)


def install(settings, tmp_path, body: str) -> None:
    program = Trellis(settings).program
    program.parent.mkdir(parents=True)
    program.write_text(f"#!{sys.executable}\nimport shutil, sys\n{body}\n")
    program.chmod(0o755)
    models = Trellis(settings).models
    models.mkdir(parents=True)
    for name in MODEL_FILES:
        (models / name).write_bytes(b"stand-in")


def test_photo_is_painted_into_the_texture_it_already_has():
    vertices, faces, uvs, washed, shape, shape_faces, colors = textured_l_shape(wash=0.6)
    picture = render(shape, shape_faces, colors, texture.Camera(azimuth=34, elevation=27, roll=0, distance=2.5))

    blended = texture.blend_photo(vertices, faces, uvs, washed, picture, meshio.vertex_normals(vertices, faces))

    assert blended is not None and blended.outline_match > 0.9
    assert 0.1 < blended.covered < 0.7  # it cannot have seen every side
    centres = uvs[faces].mean(axis=1)
    before = texture.sample_texture(washed, centres)
    after = texture.sample_texture(blended.image, centres)
    truth = colors[shape_faces].mean(axis=1)
    changed = np.abs(after - before).max(axis=1) > 0.05
    assert changed.any() and (~changed).any()
    error = lambda shown: np.abs(shown[changed] - truth[changed]).mean()
    assert error(after) < 0.5 * error(before)  # the seen side now looks like the photo


def test_detail_lands_in_place_when_the_shape_is_a_little_off():
    vertices, faces, uvs, image, shape, shape_faces, colors = textured_l_shape()
    # A chequered pattern, so that there is detail to misplace.
    check = (np.floor(shape[shape_faces].mean(axis=1) / 0.22).sum(axis=1) % 2).astype(np.float32)
    pattern = colors[shape_faces].mean(axis=1) * (0.45 + 0.55 * check[:, None])
    centres = uvs[faces].mean(axis=1)
    atlas = np.asarray(image).copy()
    for index in range(len(shape_faces)):
        x, y = index % (1024 // 12) * 12, index // (1024 // 12) * 12
        atlas[y : y + 12, x : x + 12] = np.round(pattern[index] * 255)
    image = Image.fromarray(atlas)
    # The photo shows a slightly different shape from the one the generator made.
    bent = shape.copy()
    bent[:, 0] += 0.05 * np.sin(shape[:, 1] * 3.0)
    bent[:, 1] += 0.045 * np.sin(shape[:, 0] * 3.0)
    loose = bent[shape_faces].reshape(-1, 3)
    picture = render(
        loose, np.arange(len(loose)).reshape(-1, 3), np.repeat(pattern, 3, axis=0),
        texture.Camera(azimuth=34, elevation=27, roll=0, distance=2.5), size=640,
    )

    blended = texture.blend_photo(vertices, faces, uvs, image, picture, meshio.vertex_normals(vertices, faces))

    assert blended is not None and blended.image is not None
    # Without the fine alignment this error is about 0.03.
    assert np.abs(texture.sample_texture(blended.image, centres) - pattern).mean() < 0.01


def test_a_photo_that_does_not_fit_the_model_is_not_painted():
    vertices, faces, uvs, image, *_ = textured_l_shape()
    disc = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    ImageDraw.Draw(disc).ellipse((30, 30, 270, 270), fill=(200, 40, 40, 255))
    result = texture.blend_photo(vertices, faces, uvs, image, disc, meshio.vertex_normals(vertices, faces))
    assert result is not None and result.image is None


def test_new_texture_keeps_the_rest_of_the_glb():
    data = textured_glb()
    red = Image.new("RGB", (64, 64), (255, 0, 0))

    changed = meshio.replace_base_color(data, red)

    assert meshio.validate_glb(changed) == meshio.validate_glb(data)
    vertices, faces, uvs, image = meshio.read_textured_glb(changed)
    original = meshio.read_textured_glb(data)
    assert np.allclose(vertices, original[0]) and np.allclose(uvs, original[2])
    assert image.size == (64, 64) and image.convert("RGB").getpixel((5, 5))[0] > 240


def test_full_3d_is_refused_until_it_is_installed(client):
    assert client.get("/api/health").json()["full_3d"] is False
    response = submit(client, preset="full")
    assert response.status_code == 422 and "--full-3d" in response.json()["detail"]


@needs_scripts
def test_full_3d_job(client, settings, store, tmp_path):
    result = tmp_path / "result.glb"
    result.write_bytes(textured_glb())
    install(settings, tmp_path, f"shutil.copy({str(result)!r}, sys.argv[2])")
    assert client.get("/api/health").json()["full_3d"] is True
    job_id = submit(client, photo(fmt="PNG", transparent=True), preset="full").json()["id"]

    process_job(store, FakeEngine(), store.claim_next())

    job = client.get(f"/api/jobs/{job_id}").json()
    assert (job["state"], job["preset_used"]) == ("ready", "full"), job["error"]
    assert "generating_all_sides" in job["stats"]["seconds"] and job["stats"]["seed"] >= 0
    assert job["stats"]["photo_detail"] in (True, False)
    served = client.get(f"/api/jobs/{job_id}/model").content
    assert meshio.validate_glb(served)[1] == job["triangles"]
    assert next(iter(trimesh.load(BytesIO(served), file_type="glb").geometry.values())).visual.uv is not None
    assert Image.open(BytesIO(client.get(f"/api/jobs/{job_id}/thumbnail").content)).size == (256, 256)


@needs_scripts
def test_full_3d_cuts_out_the_background_first(client, settings, store, tmp_path):
    result = tmp_path / "result.glb"
    result.write_bytes(textured_glb())
    install(settings, tmp_path, f"shutil.copy({str(result)!r}, sys.argv[2])")
    job_id = submit(client, photo(), preset="full", remove_background=False).json()["id"]
    asked = []

    def cut(image):
        asked.append(image)
        cut_out = image.convert("RGBA")
        cut_out.putalpha(Image.new("L", image.size, 0))
        cut_out.putalpha(cut_out.getchannel("R").point(lambda v: 255 if v < 240 else 0))
        return cut_out

    process_job(store, FakeEngine(), store.claim_next(), cut)

    assert len(asked) == 1 and store.get(job_id)["state"] == "ready"


@needs_scripts
@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("print('CUDA error: out of memory'); sys.exit(1)", FULL_OOM_MESSAGE),
        ("sys.exit(3)", "code 3"),
    ],
)
def test_full_3d_failure_is_explained(client, settings, store, tmp_path, body, message):
    install(settings, tmp_path, body)
    job_id = submit(client, photo(fmt="PNG", transparent=True), preset="full").json()["id"]
    process_job(store, FakeEngine(), store.claim_next())
    job = store.get(job_id)
    assert job["state"] == "failed" and message in job["error"]
