"""Put a Figure together: the shape from Hunyuan3D-2, colours from TripoSR, the picture in front.

Hunyuan3D-2 makes shape only. TripoSR, which the app already has, colours every side of its own
coarser model, so those colours are copied across; then the picture is laid on what it shows.
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

from . import detail, meshio, texture
from .config import PRESETS
from .hunyuan import Hunyuan
from .images import frame_on_grey

log = logging.getLogger("model3d.figure")

MIN_PHOTO_MATCH = texture.MIN_BLEND_MATCH  # below this the picture would sit visibly off the shape
NEIGHBOURS = 32  # colours averaged per point: the single nearest one gives blotchy tiles


def copy_colors(vertices: np.ndarray, coarse_vertices: np.ndarray, coarse_colors: np.ndarray) -> np.ndarray:
    """Colours for `vertices` from a coarser model of the same subject, matched box to box."""
    low, size = vertices.min(axis=0), np.maximum(np.ptp(vertices, axis=0), 1e-9)
    inside = (vertices - low) / size * np.ptp(coarse_vertices, axis=0) + coarse_vertices.min(axis=0)
    k = min(NEIGHBOURS, len(coarse_vertices))
    distance, nearest = cKDTree(coarse_vertices).query(inside, k=k, workers=-1)
    distance, nearest = distance.reshape(len(vertices), k), nearest.reshape(len(vertices), k)
    weight = 1 / (distance + max(float(np.median(distance[:, -1])) / 4, 1e-6))
    colors = (coarse_colors[nearest] * weight[..., None]).sum(axis=1) / weight.sum(axis=1)[:, None]
    return colors.astype(np.float32)


def load_shape(path: Path, target: int = detail.TARGET_FACES) -> tuple[np.ndarray, np.ndarray]:
    """The raw shape, thinned, without loose specks, its triangles facing outwards."""
    mesh = trimesh.load(path, process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        raise ValueError("The model produced no surface for this image.")
    if len(faces) > target:
        vertices, faces = fast_simplification.simplify(vertices, faces, target_reduction=1 - target / len(faces))
        vertices, faces = vertices.astype(np.float32), faces.astype(np.int64)
    vertices, faces, _ = detail.drop_fragments(vertices, faces, vertices)  # it has no colours yet
    if trimesh.Trimesh(vertices, faces, process=False).volume < 0:
        faces = faces[:, ::-1]
    return vertices, faces


def build_figure(
    hunyuan: Hunyuan, engine, image: Image.Image, directory: Path, timed, seed: int
) -> tuple[bytes, tuple, float | None, bool]:
    """Returns (GLB bytes, (vertices, faces, colours) for the thumbnail, outline match, whether
    the picture was laid on)."""
    subject, raw = directory / "figure_input.png", directory / "figure.ply"
    image.save(subject)
    framed = frame_on_grey(image)
    codes = timed("reconstructing", lambda: engine.reconstruct(framed))
    coarse_vertices, coarse_faces, coarse_colors = timed(
        "extracting_mesh", lambda: engine.extract(codes, PRESETS["draft"])
    )
    codes = None

    engine.offload()  # the shape model needs the GPU memory
    try:
        timed("shaping_figure", lambda: hunyuan.generate(subject, raw, directory / "hunyuan.log", seed))
    finally:
        engine.restore()

    def colour():
        vertices, faces = load_shape(raw)
        kept, _, kept_colors = detail.drop_fragments(coarse_vertices, coarse_faces.astype(np.int64), coarse_colors)
        return vertices, faces, copy_colors(vertices, kept, kept_colors)

    vertices, faces, colors = timed("colouring", colour)
    normals = meshio.vertex_normals(vertices, faces)

    def add_photo_detail():
        try:
            return texture.project_photo(vertices, faces, colors, image, normals, MIN_PHOTO_MATCH)
        except Exception:
            log.warning("The figure keeps its estimated colours\n%s", traceback.format_exc())
            return None

    shown = timed("adding_photo_detail", add_photo_detail)
    if shown:
        data = meshio.write_glb(
            shown.vertices, shown.faces, shown.colors, shown.normals, shown.uvs, shown.image, double_sided=True
        )
        drawn, match = (shown.vertices, shown.faces, shown.preview), shown.outline_match
    else:
        data = meshio.write_glb(vertices, faces, colors, normals, double_sided=True)
        drawn, match = (vertices, faces, colors), None
    raw.unlink()
    return data, drawn, match, bool(shown)
