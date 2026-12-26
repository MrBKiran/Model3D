"""Photo detail: find the camera for a picture of a known shape and project it back."""

from io import BytesIO

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from conftest import FakeEngine, photo, submit
from model3d import meshio, texture
from model3d.worker import process_job


def l_shape():
    """An L-shaped block with a different colour on each side: no two views look alike."""
    mesh = trimesh.util.concatenate(
        [
            trimesh.creation.box(extents=(2.0, 0.5, 0.8), transform=trimesh.transformations.translation_matrix((0, 0, 0))),
            trimesh.creation.box(extents=(0.5, 1.0, 0.8), transform=trimesh.transformations.translation_matrix((-0.75, 0.75, 0))),
        ]
    ).subdivide_to_size(0.12)
    normals = mesh.face_normals[[f[0] for f in mesh.vertex_faces]]
    colors = 0.5 + 0.45 * normals
    return mesh.vertices.astype(np.float32), mesh.faces.astype(np.int64), colors.astype(np.float32)


def render(vertices, faces, colors, camera, size=360):
    """Draw the mesh from `camera` with a transparent background, far faces first."""
    flat, depth = camera.view(texture.normalise(vertices))
    low, high = flat.min(axis=0), flat.max(axis=0)
    px = (flat - (low + high) / 2) * (size * 0.8 / (high - low).max()) + size / 2
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for face in np.argsort(-depth[faces].mean(axis=1)):
        fill = tuple(int(v * 255) for v in colors[faces[face]].mean(axis=0)) + (255,)
        draw.polygon([tuple(px[i]) for i in faces[face]], fill=fill, outline=fill)
    return image


def test_photo_is_projected_from_the_camera_that_took_it():
    vertices, faces, colors = l_shape()
    taken = texture.Camera(azimuth=34, elevation=27, roll=0, distance=2.5)
    picture = render(vertices, faces, colors, taken)
    normals = meshio.vertex_normals(vertices, faces)

    result = texture.project_photo(vertices, faces, colors, picture, normals)

    assert result is not None and result.outline_match > 0.93
    assert 0.15 < result.covered < 0.7  # it cannot have seen every side
    assert result.uvs.min() >= 0 and result.uvs.max() <= 1
    data = meshio.write_glb(result.vertices, result.faces, result.colors, result.normals, result.uvs, result.image)
    assert meshio.validate_glb(data)[1] == len(faces)
    loaded = next(iter(trimesh.load(BytesIO(data), file_type="glb", process=False).geometry.values()))
    assert loaded.visual.material.baseColorTexture.size == result.image.size


def test_shape_without_colours_is_still_lined_up():
    vertices, faces, colors = l_shape()
    picture = render(vertices, faces, colors, texture.Camera(azimuth=-40, elevation=35, roll=0, distance=2.5))
    result = texture.project_photo(vertices, faces, None, picture, meshio.vertex_normals(vertices, faces))
    assert result is not None and result.outline_match > 0.93


def test_photo_with_a_background_is_left_alone():
    vertices, faces, colors = l_shape()
    picture = Image.new("RGB", (100, 100), "white")
    assert texture.project_photo(vertices, faces, colors, picture, meshio.vertex_normals(vertices, faces)) is None


@pytest.mark.parametrize("broken", [False, True])
def test_job_finishes_with_or_without_photo_detail(client, store, monkeypatch, broken):
    if broken:
        monkeypatch.setattr(texture, "project_photo", lambda *args: 1 / 0)
    job_id = submit(client, data=photo(fmt="PNG", transparent=True)).json()["id"]
    process_job(store, FakeEngine(), store.claim_next())
    job = store.get(job_id)
    assert job["state"] == "ready"
    assert "adding_photo_detail" in job["stats"]
