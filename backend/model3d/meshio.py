"""Write and check self-contained GLB files with vertex colour or a photo texture, and draw thumbnails."""

from __future__ import annotations

import json
import struct
from io import BytesIO

import numpy as np
import trimesh
from PIL import Image

FLOAT, UNSIGNED_SHORT, UNSIGNED_INT = 5126, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    face_normals = np.cross(b - a, c - a)  # length is twice the area: area weighting for free
    normals = np.zeros_like(vertices, dtype=np.float64)
    for i in range(3):
        np.add.at(normals, faces[:, i], face_normals)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0)
    normals[length[:, 0] == 0] = (0.0, 1.0, 0.0)
    return normals.astype(np.float32)


def srgb_to_linear(colors: np.ndarray) -> np.ndarray:
    """glTF vertex colours are linear; the network predicts sRGB like the photos it learned from."""
    colors = np.clip(colors, 0.0, 1.0)
    return np.where(colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055) ** 2.4)


def write_glb(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors_srgb: np.ndarray,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    texture: Image.Image | None = None,
    double_sided: bool = False,
) -> bytes:
    """`texture` with `uvs` adds a photo texture; it is multiplied by the vertex colours."""
    if len(faces) == 0 or len(vertices) == 0:
        raise ValueError("The mesh is empty.")
    positions = np.asarray(vertices, dtype=np.float32)
    indices = np.asarray(faces, dtype=np.uint32).reshape(-1)
    if normals is None:
        normals = vertex_normals(positions, np.asarray(faces))
    rgba = np.ones((len(positions), 4), dtype=np.float32)
    rgba[:, :3] = srgb_to_linear(np.asarray(colors_srgb, dtype=np.float32)[:, :3])
    colors = np.round(rgba * 65535).astype(np.uint16)

    count = len(positions)
    attributes = {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}
    accessors = [
        {
            "bufferView": 0, "componentType": FLOAT, "count": count, "type": "VEC3",
            "min": positions.min(axis=0).tolist(), "max": positions.max(axis=0).tolist(),
        },
        {"bufferView": 1, "componentType": FLOAT, "count": count, "type": "VEC3"},
        {"bufferView": 2, "componentType": UNSIGNED_SHORT, "normalized": True, "count": count, "type": "VEC4"},
        {"bufferView": 3, "componentType": UNSIGNED_INT, "count": len(indices), "type": "SCALAR"},
    ]
    chunks = [
        (positions.tobytes(), ARRAY_BUFFER),
        (np.asarray(normals, dtype=np.float32).tobytes(), ARRAY_BUFFER),
        (colors.tobytes(), ARRAY_BUFFER),
        (indices.tobytes(), ELEMENT_ARRAY_BUFFER),
    ]
    material = {
        "name": "vertex-colour",
        "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 0.85},
    }
    if double_sided:
        material["doubleSided"] = True
    extra: dict = {}
    if texture is not None and uvs is not None:
        attributes["TEXCOORD_0"] = len(accessors)
        accessors.append({"bufferView": len(chunks), "componentType": FLOAT, "count": count, "type": "VEC2"})
        chunks.append((np.asarray(uvs, dtype=np.float32).tobytes(), ARRAY_BUFFER))
        encoded = BytesIO()
        texture.convert("RGB").save(encoded, "JPEG", quality=92, subsampling=0)
        extra = {
            "images": [{"bufferView": len(chunks), "mimeType": "image/jpeg"}],
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
            "textures": [{"source": 0, "sampler": 0}],
        }
        chunks.append((encoded.getvalue(), None))
        material["name"] = "photo"
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}

    views, body, offset = [], [], 0
    for chunk, target in chunks:
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(chunk)}
        if target:
            view["target"] = target
        views.append(view)
        chunk += b"\x00" * (-len(chunk) % 4)
        body.append(chunk)
        offset += len(chunk)
    document = {
        "asset": {"version": "2.0", "generator": "Model3D Studio"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "model"}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": 3, "material": 0}]}],
        "materials": [material],
        "buffers": [{"byteLength": offset}],
        "bufferViews": views,
        "accessors": accessors,
        **extra,
    }
    header = json.dumps(document, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    data = b"".join(body)
    total = 12 + 8 + len(header) + 8 + len(data)
    return b"".join(
        [
            struct.pack("<4sII", b"glTF", 2, total),
            struct.pack("<I4s", len(header), b"JSON"),
            header,
            struct.pack("<I4s", len(data), b"BIN\x00"),
            data,
        ]
    )


def validate_glb(data: bytes) -> tuple[int, int]:
    """Re-read the file with an independent parser. Returns (vertices, triangles)."""
    if len(data) < 20 or data[:4] != b"glTF" or struct.unpack("<I", data[8:12])[0] != len(data):
        raise ValueError("Not a complete GLB file.")
    scene = trimesh.load(BytesIO(data), file_type="glb", process=False)
    meshes = list(scene.geometry.values())
    vertices = sum(len(m.vertices) for m in meshes)
    triangles = sum(len(m.faces) for m in meshes)
    if not triangles or not all(np.isfinite(m.vertices).all() for m in meshes):
        raise ValueError("The GLB has no usable geometry.")
    return vertices, triangles


def read_textured_glb(data: bytes):
    """(vertices, faces, uvs, base colour image) of a one-mesh textured GLB, else None.

    Vertices are where the viewer shows them; texture coordinates keep glTF's top-left origin.
    """
    scene = trimesh.load(BytesIO(data), file_type="glb", process=False)
    nodes = list(scene.graph.nodes_geometry)
    if len(nodes) != 1:
        return None
    transform, name = scene.graph[nodes[0]]
    mesh = scene.geometry[name]
    uv = getattr(mesh.visual, "uv", None)
    image = getattr(getattr(mesh.visual, "material", None), "baseColorTexture", None)
    if uv is None or image is None:
        return None
    vertices = trimesh.transformations.transform_points(mesh.vertices, transform).astype(np.float32)
    uvs = np.column_stack([uv[:, 0], 1.0 - uv[:, 1]]).astype(np.float32)  # trimesh counts from the bottom
    return vertices, np.asarray(mesh.faces, dtype=np.int64), uvs, image


def replace_base_color(data: bytes, image: Image.Image) -> bytes:
    """The same GLB with another picture as its base colour; everything else is kept."""
    header_length = struct.unpack("<I", data[12:16])[0]
    document = json.loads(data[20 : 20 + header_length])
    body = data[28 + header_length :]
    material = document["materials"][document["meshes"][0]["primitives"][0]["material"]]
    texture = document["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    picture = document["images"][texture["source"]]
    encoded = BytesIO()
    if picture["mimeType"] == "image/jpeg":
        image.convert("RGB").save(encoded, "JPEG", quality=92, subsampling=0)
    else:
        picture["mimeType"] = "image/png"
        image.save(encoded, "PNG", compress_level=6)

    chunks, offset = [], 0
    order = sorted(range(len(document["bufferViews"])), key=lambda i: document["bufferViews"][i].get("byteOffset", 0))
    end = 0
    for index in order:
        view = document["bufferViews"][index]
        start = view.get("byteOffset", 0)
        if view.get("buffer", 0) != 0 or start < end:
            raise ValueError("This GLB's layout cannot be edited.")
        end = start + view["byteLength"]
        chunk = encoded.getvalue() if index == picture["bufferView"] else body[start:end]
        view["byteOffset"], view["byteLength"] = offset, len(chunk)
        chunk += b"\x00" * (-len(chunk) % 4)
        chunks.append(chunk)
        offset += len(chunk)
    document["buffers"][0]["byteLength"] = offset
    header = json.dumps(document, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    binary = b"".join(chunks)
    total = 12 + 8 + len(header) + 8 + len(binary)
    return b"".join(
        [
            struct.pack("<4sII", b"glTF", 2, total),
            struct.pack("<I4s", len(header), b"JSON"),
            header,
            struct.pack("<I4s", len(binary), b"BIN\x00"),
            binary,
        ]
    )


def thumbnail(vertices: np.ndarray, faces: np.ndarray, colors_srgb: np.ndarray, size: int = 256) -> bytes:
    """A small three-quarter view drawn on the CPU by splatting vertices (no OpenGL needed)."""
    canvas = size * 2
    yaw, pitch = np.radians(-30.0), np.radians(20.0)
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    rotation = rx @ ry
    normals = vertex_normals(np.asarray(vertices, dtype=np.float32), np.asarray(faces)) @ rotation.T
    # Face centres fill the gaps between vertices on coarse meshes.
    centres = np.asarray(vertices)[faces].mean(axis=1)
    points = np.concatenate([vertices, centres]) @ rotation.T
    colors = np.concatenate([colors_srgb[:, :3], np.asarray(colors_srgb)[faces][..., :3].mean(axis=1)])
    normals = np.concatenate([normals, normals[faces].mean(axis=1)])
    every = max(1, len(points) // 400_000)  # a dense mesh needs far fewer points than it has
    points, colors, normals = points[::every], colors[::every], normals[::every]

    low, high = points.min(axis=0), points.max(axis=0)
    scale = canvas * 0.86 / max((high - low)[:2].max(), 1e-6)
    xy = (points[:, :2] - (low + high)[:2] / 2) * scale
    px = np.clip(np.round(canvas / 2 + xy[:, 0]).astype(int), 1, canvas - 3)
    py = np.clip(np.round(canvas / 2 - xy[:, 1]).astype(int), 1, canvas - 3)
    light = np.array([0.35, 0.55, 0.76])
    shade = 0.62 + 0.45 * np.clip(normals @ (light / np.linalg.norm(light)), 0, 1)
    rgb = np.clip(colors * shade[:, None] * 255, 0, 255).astype(np.uint8)

    offsets = [(dx, dy) for dx in (-1, 0, 1, 2) for dy in (-1, 0, 1, 2)]
    pixel = np.concatenate([(py + dy) * canvas + (px + dx) for dx, dy in offsets])
    depth = np.tile(points[:, 2], len(offsets))
    source = np.tile(np.arange(len(points)), len(offsets))
    order = np.lexsort((-depth, pixel))  # nearest first within each pixel
    pixel, source = pixel[order], source[order]
    unique, first = np.unique(pixel, return_index=True)
    image = np.zeros((canvas * canvas, 4), dtype=np.uint8)
    image[unique, :3] = rgb[source[first]]
    image[unique, 3] = 255
    out = BytesIO()
    Image.fromarray(image.reshape(canvas, canvas, 4), "RGBA").resize((size, size), Image.LANCZOS).save(out, "PNG")
    return out.getvalue()
