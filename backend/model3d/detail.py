"""Keep the fine detail of a Full 3D model.

trellis-cli writes a small textured GLB (150k or 300k triangles) and, next to it, the raw
mesh it was made from: millions of triangles with a colour per vertex. The small one has
lost bolts, teeth and seams that the raw one still has. So the app simplifies the raw mesh
itself, far less harshly. The raw mesh comes with its own axes, stray fragments and
triangles facing either way, which are put right here.
"""

from __future__ import annotations

from itertools import permutations, product
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .texture import surface_samples

TARGET_FACES = 1_000_000  # about 30 MB as a GLB, which a laptop's browser still turns smoothly
FRAGMENT_FACES = 500  # loose pieces smaller than this are noise from the shape decoder


def from_raw(path: Path, reference: np.ndarray, target: int = TARGET_FACES):
    """(vertices, faces, colours) from the raw PLY, placed like the `reference` vertices."""
    mesh = trimesh.load(path, process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if mesh.visual.kind != "vertex" or len(faces) == 0:
        raise ValueError("The raw mesh has no vertex colours or no triangles.")
    colors = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)[:, :3] / 255.0

    if len(faces) > target:
        points, fewer = fast_simplification.simplify(vertices, faces, target_reduction=1 - target / len(faces))
        points, faces = points.astype(np.float32), fewer.astype(np.int64)
        colors = colors[cKDTree(vertices).query(points, workers=-1)[1]]
        vertices = points
    vertices, faces, colors = drop_fragments(vertices, faces, colors)
    vertices = match_axes(vertices, reference)
    return vertices, orient_outwards(vertices, faces), colors


def drop_fragments(vertices, faces, colors, smallest: int = FRAGMENT_FACES):
    links = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(links), dtype=np.int8), (links[:, 0], links[:, 1])), shape=(len(vertices),) * 2)
    _, label = connected_components(graph, directed=False)
    sizes = np.bincount(label[faces[:, 0]], minlength=label.max() + 1)
    kept = faces[sizes[label[faces[:, 0]]] >= min(smallest, sizes.max())]
    used, faces = np.unique(kept, return_inverse=True)
    return vertices[used], faces.reshape(-1, 3), colors[used]


def _turns():
    """The 24 ways of laying one set of axes on another without mirroring."""
    for order in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            turn = np.zeros((3, 3), dtype=np.float32)
            turn[range(3), order] = signs
            if np.linalg.det(turn) > 0:
                yield turn


def match_axes(vertices: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Turn, scale and move `vertices` onto `reference`, a coarser copy of the same shape."""

    def box(points):
        low, high = points.min(axis=0), points.max(axis=0)
        return (low + high) / 2, max(float((high - low).max()), 1e-9)

    centre, size = box(vertices)
    goal_centre, goal_size = box(reference)
    unit = (vertices - centre) / size
    goal = ((reference - goal_centre) / goal_size)[:: max(1, len(reference) // 3000)]
    tree = cKDTree(unit[:: max(1, len(unit) // 100_000)])
    turn = min(_turns(), key=lambda t: float(np.mean(tree.query(goal @ t)[0])))
    return ((unit @ turn.T) * goal_size + goal_centre).astype(np.float32)


def orient_outwards(vertices: np.ndarray, faces: np.ndarray, size: int = 512) -> np.ndarray:
    """Make each triangle face whoever can see it, so that the model is lit and drawn correctly.

    The model is looked at from 26 directions; a triangle that is seen should turn its front
    to the viewer. Flood-filling the inside does not work here: the raw mesh has holes.
    """
    centred = vertices - (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    centred = centred * (0.49 * size / np.linalg.norm(centred, axis=1).max())
    corners = centred[faces]
    centres = corners.mean(axis=1)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    # Points all over the surface hide what is behind it, also between the triangle centres.
    cover = np.concatenate([centres, surface_samples(centred, faces, None, count=1_500_000)[0]])

    score = np.zeros(len(faces), dtype=np.int16)
    for towards in product((-1, 0, 1), repeat=3):
        if not any(towards):
            continue
        z = np.array(towards, dtype=np.float32) / np.linalg.norm(towards)
        x = np.cross((1, 0, 0) if abs(z[1]) > 0.9 else (0, 1, 0), z).astype(np.float32)
        x /= np.linalg.norm(x)
        y = np.cross(z, x).astype(np.float32)

        def pixel(points):
            return (points @ y + size / 2).astype(np.int64) * size + (points @ x + size / 2).astype(np.int64)

        nearest = np.full(size * size, -np.inf, dtype=np.float32)
        np.maximum.at(nearest, pixel(cover), (cover @ z).astype(np.float32))
        seen = centres @ z >= nearest[pixel(centres)] - 1.5
        score[seen] += np.sign(normals[seen] @ z).astype(np.int16)

    faces = faces.copy()
    faces[score < 0] = faces[score < 0][:, ::-1]
    # Triangles nobody sees, or seen as often from either side, agree with their neighbours.
    unsure = score == 0
    for _ in range(3):
        if not unsure.any():
            break
        around = np.zeros((len(vertices), 3), dtype=np.float32)  # summed normals of the settled faces
        sure = faces[~unsure]
        a, b, c = (vertices[sure[:, i]] for i in range(3))
        normal = np.cross(b - a, c - a)
        for i in range(3):
            np.add.at(around, sure[:, i], normal)
        picked = faces[unsure]
        a, b, c = (vertices[picked[:, i]] for i in range(3))
        agree = (np.cross(b - a, c - a) * around[picked].sum(axis=1)).sum(axis=1)
        picked[agree < 0] = picked[agree < 0][:, ::-1]
        faces[unsure] = picked
        unsure[unsure] = agree == 0
    return faces
