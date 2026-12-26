"""Put the photo's own pixels on the side of the model that the photo shows.

The network's colours are a soft estimate. The photo itself is sharp, so we work out
where the camera stood (by matching the model's outline and colours to the photo) and
project the photo back onto the surfaces that camera could see. Hidden surfaces keep the
model's colours. Coordinates are glTF's: Y up, front facing +Z.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter, median_filter
from scipy.spatial import cKDTree
from skimage.registration import optical_flow_tvl1

MAX_TEXTURE = 2048
WHITE_ROWS = 64  # a blank strip below the photo, for surfaces the camera never saw
MIN_OUTLINE_MATCH = 0.72  # below this the camera estimate is not trusted
MIN_BLEND_MATCH = 0.8  # lower would risk ghosting even after the fine alignment
MIN_BLEND_LIKENESS = 0.3  # outlines alone can fit by chance: the colours must agree too
FLOW_SIZE = 768  # the fine alignment runs on pictures no larger than this


@dataclass
class Camera:
    """Looks at the model's centre from `distance` model-widths away."""

    azimuth: float
    elevation: float
    roll: float
    distance: float
    scale: float = 1.0  # pixels per model-width at the centre
    x: float = 0.0  # where the centre lands in the photo
    y: float = 0.0

    def rotation(self) -> np.ndarray:
        a, e, r = np.radians([self.azimuth, self.elevation, self.roll])
        turn = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        tilt = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
        spin = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
        return spin @ tilt @ turn

    def view(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Model-space points (centred, unit size) to flat coordinates and depth."""
        turned = points @ self.rotation().T
        depth = self.distance - turned[:, 2]
        flat = turned[:, :2] * (self.distance / depth)[:, None]
        flat[:, 1] *= -1  # image rows grow downwards
        return flat, depth

    def pixels(self, flat: np.ndarray) -> np.ndarray:
        return flat * self.scale + (self.x, self.y)


def normalise(vertices: np.ndarray) -> np.ndarray:
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    return (vertices - (low + high) / 2) / max(float((high - low).max()), 1e-9)


def _align(camera: Camera, flat: np.ndarray, box: tuple[float, float, float, float]) -> None:
    """Choose scale and position so the projected outline fills the photo's outline."""
    low, high = flat.min(axis=0), flat.max(axis=0)
    size = np.maximum(high - low, 1e-9)
    left, top, right, bottom = box
    camera.scale = float(np.sqrt((right - left) / size[0] * (bottom - top) / size[1]))
    camera.x, camera.y = (np.array([left + right, top + bottom]) - (low + high) * camera.scale) / 2


class _Matcher:
    """Scores a camera by how well the model, seen from it, matches the photo."""

    def __init__(self, points: np.ndarray, colors: np.ndarray | None, photo: Image.Image, size: int):
        rgba = photo.convert("RGBA")
        ratio = size / max(rgba.size)
        small = rgba.resize((max(1, round(rgba.width * ratio)), max(1, round(rgba.height * ratio))), Image.LANCZOS)
        data = np.asarray(small, dtype=np.float32) / 255.0
        self.ratio = ratio
        self.height, self.width = data.shape[:2]
        self.mask = data[..., 3] > 0.5
        self.rgb = data[..., :3]
        rows, cols = np.nonzero(self.mask)
        if len(rows) < 50:
            raise ValueError("The photo has no usable outline.")
        self.box = (cols.min(), rows.min(), cols.max() + 1, rows.max() + 1)
        self.points, self.colors = points, colors
        self.edges = _edges(data[..., :3].mean(axis=2)) * self.mask

    def score(self, camera: Camera, align: bool) -> tuple[float, float]:
        """Returns (total, outline overlap). `camera` is in small-photo pixels."""
        flat, depth = camera.view(self.points)
        if align:
            _align(camera, flat, self.box)
        px = np.floor(camera.pixels(flat)).astype(np.int64)
        inside = (px[:, 0] >= 0) & (px[:, 0] < self.width) & (px[:, 1] >= 0) & (px[:, 1] < self.height)
        order = np.argsort(-depth[inside])  # far first, so nearer points overwrite
        index = (px[inside, 1] * self.width + px[inside, 0])[order]
        drawn = np.zeros(self.height * self.width, dtype=bool)
        drawn[index] = True
        drawn = _close(drawn.reshape(self.height, self.width))
        union = np.count_nonzero(drawn | self.mask)
        overlap = np.count_nonzero(drawn & self.mask) / max(union, 1)

        flat_index = np.flatnonzero(drawn & self.mask)
        hit = np.zeros(self.height * self.width, dtype=np.int64) - 1
        hit[index] = np.flatnonzero(inside)[order]
        flat_index = flat_index[hit[flat_index] >= 0]
        if len(flat_index) < 50:
            return overlap, overlap
        if self.colors is not None:
            likeness = _correlation(self.colors[hit[flat_index]], self.rgb.reshape(-1, 3)[flat_index])
        else:  # shape only: compare where the depth jumps with where the photo has edges
            relief = np.zeros(self.height * self.width)
            relief[flat_index] = depth[hit[flat_index]]
            relief = _edges(relief.reshape(self.height, self.width)).reshape(-1)
            likeness = _correlation(relief[flat_index], self.edges.reshape(-1)[flat_index])
        return overlap + 0.5 * max(likeness, 0.0), overlap


def _close(mask: np.ndarray) -> np.ndarray:
    """Fill the pin-holes left between splatted points."""
    grown = mask.copy()
    grown[1:] |= mask[:-1]
    grown[:-1] |= mask[1:]
    grown[:, 1:] |= grown[:, :-1].copy()
    grown[:, :-1] |= grown[:, 1:].copy()
    shrunk = grown.copy()
    shrunk[1:] &= grown[:-1]
    shrunk[:-1] &= grown[1:]
    shrunk[:, 1:] &= shrunk[:, :-1].copy()
    shrunk[:, :-1] &= shrunk[:, 1:].copy()
    return shrunk | mask


def _edges(image: np.ndarray) -> np.ndarray:
    dy, dx = np.gradient(image)
    return np.hypot(dx, dy)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(len(a), -1) - a.reshape(len(a), -1).mean(axis=0)
    b = b.reshape(len(b), -1) - b.reshape(len(b), -1).mean(axis=0)
    spread = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / spread) if spread > 1e-9 else 0.0


def surface_samples(
    points: np.ndarray, faces: np.ndarray, colors: np.ndarray | None, count: int = 48000
) -> tuple[np.ndarray, np.ndarray | None]:
    """Points spread evenly over the surface, so large triangles leave no holes."""
    rng = np.random.default_rng(0)
    a, b, c = (points[faces[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    face = rng.choice(len(faces), size=count, p=area / area.sum())
    root, along = np.sqrt(rng.random(count)), rng.random(count)
    weights = np.stack([1 - root, root * (1 - along), root * along], axis=1)[..., None]
    samples = (points[faces[face]] * weights).sum(axis=1)
    return samples, None if colors is None else (colors[:, :3][faces[face]] * weights).sum(axis=1)


def fit_camera(
    points: np.ndarray, colors: np.ndarray | None, photo: Image.Image, search: int = 4
) -> tuple[Camera, float]:
    """Find the camera for `photo`. Returns it in full-photo pixels with the outline overlap."""

    def thinned(count: int, size: int) -> _Matcher:
        pick = np.linspace(0, len(points) - 1, min(count, len(points))).astype(np.int64)
        return _Matcher(points[pick], None if colors is None else colors[pick], photo, size)

    coarse = thinned(9000, 96)
    candidates = []
    for azimuth in range(-180, 180, 10):
        for elevation in range(-20, 90, 10):
            for roll in (-30, -15, 0, 15, 30):
                camera = Camera(azimuth, elevation, roll, 2.5)
                candidates.append((coarse.score(camera, align=True)[0], azimuth, elevation, roll))
    candidates.sort(reverse=True)

    fine = thinned(len(points), 224)
    best, best_score, best_overlap = None, -1.0, 0.0
    for _, azimuth, elevation, roll in candidates[:search]:
        camera = Camera(azimuth, elevation, roll, 2.5)
        score, overlap = fine.score(camera, align=True)
        # Coordinate descent over every parameter, halving the steps when stuck.
        steps = {"azimuth": 5.0, "elevation": 5.0, "roll": 5.0, "distance": 0.6,
                 "scale": camera.scale * 0.04, "x": 4.0, "y": 4.0}
        for _round in range(60):
            improved = False
            for name, step in steps.items():
                for sign in (1, -1):
                    trial = Camera(**vars(camera))
                    setattr(trial, name, getattr(trial, name) + sign * step)
                    if trial.distance < 1.2:
                        continue
                    trial_score, trial_overlap = fine.score(trial, align=False)
                    if trial_score > score + 1e-5:
                        camera, score, overlap, improved = trial, trial_score, trial_overlap, True
                        break
            if not improved:
                steps = {name: step / 2 for name, step in steps.items()}
                if steps["azimuth"] < 0.3:
                    break
        if score > best_score:
            best, best_score, best_overlap = camera, score, overlap
    best.scale /= fine.ratio
    best.x /= fine.ratio
    best.y /= fine.ratio
    return best, best_overlap


def _raster(tri: np.ndarray, width: int, height: int):
    """Every pixel inside every triangle, in blocks: (face, x, y, barycentric weights)."""
    low = np.clip(np.floor(tri.min(axis=1)).astype(np.int64), 0, (width - 1, height - 1))
    high = np.clip(np.ceil(tri.max(axis=1)).astype(np.int64), 0, (width - 1, height - 1))
    span = high - low + 1
    for start in range(0, len(tri), 20000):
        part = slice(start, start + 20000)
        counts = span[part, 0] * span[part, 1]
        face = np.repeat(np.arange(len(counts)), counts)
        offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        wide = span[part, 0][face]
        x = low[part, 0][face] + offset % wide
        y = low[part, 1][face] + offset // wide
        a, b, c = (tri[part][face, i] for i in range(3))
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        area = np.where(np.abs(area) < 1e-9, np.nan, area)
        cx, cy = x + 0.5, y + 0.5
        wb = ((cx - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (cy - a[:, 1])) / area
        wc = ((b[:, 0] - a[:, 0]) * (cy - a[:, 1]) - (cx - a[:, 0]) * (b[:, 1] - a[:, 1])) / area
        wa = 1 - wb - wc
        within = (wa >= -0.01) & (wb >= -0.01) & (wc >= -0.01)
        yield face[within] + start, x[within], y[within], np.stack([wa, wb, wc], axis=1)[within]


def depth_buffer(px: np.ndarray, depth: np.ndarray, faces: np.ndarray, width: int, height: int) -> np.ndarray:
    """Nearest depth at every pixel, by rasterising every triangle."""
    buffer = np.full(width * height, np.inf)
    for face, x, y, weights in _raster(px[faces], width, height):
        np.minimum.at(buffer, y * width + x, (depth[faces[face]] * weights).sum(axis=1))
    return buffer.reshape(height, width)


def _bleed(rgba: np.ndarray, rounds: int = 24) -> np.ndarray:
    """Spread the object's edge colours outwards so no dark fringe gets sampled."""
    rgb = rgba[..., :3].astype(np.float32)
    known = rgba[..., 3] > 200
    for _ in range(rounds):
        total = np.zeros_like(rgb)
        count = np.zeros(known.shape, dtype=np.float32)
        for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
            near = np.roll(known, shift, axis)
            total += np.roll(rgb, shift, axis) * near[..., None]
            count += near
        new = ~known & (count > 0)
        rgb[new] = total[new] / count[new, None]
        known |= new
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _match_colors(colors: np.ndarray, points: np.ndarray, gap: np.ndarray, seen_points: np.ndarray) -> np.ndarray:
    """Shift hidden colours towards the photo so there is no visible seam between them.

    `gap` is how far the photo differs from the model on the surfaces it shows. Next to
    those surfaces the whole gap is applied; further away only the typical gap.
    """
    typical = np.median(gap, axis=0)
    distance, index = cKDTree(seen_points).query(points, k=min(8, len(seen_points)))
    distance, index = distance.reshape(len(points), -1), index.reshape(len(points), -1)
    local = gap[index].mean(axis=1)
    near = np.exp(-distance[:, 0] / 0.04)[:, None]  # fades over a few percent of the model
    return np.clip(colors + near * local + (1 - near) * typical, 0, 1).astype(np.float32)


def _subject(photo: Image.Image) -> Image.Image | None:
    """The cut-out object with a small margin, or None if there is no usable outline."""
    rgba = photo.convert("RGBA")
    if np.asarray(rgba)[..., 3].min() > 250:
        return None  # no cut-out, so there is no outline to match
    left, top, right, bottom = rgba.getchannel("A").point(lambda v: 255 if v > 127 else 0).getbbox() or (0, 0, 0, 0)
    if right - left < 32 or bottom - top < 32:
        return None
    margin = max(right - left, bottom - top) // 25 + 2
    rgba = rgba.crop((left - margin, top - margin, right + margin, bottom + margin))
    if max(rgba.size) > MAX_TEXTURE:
        rgba.thumbnail((MAX_TEXTURE, MAX_TEXTURE), Image.LANCZOS)
    return rgba


@dataclass
class Textured:
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray  # sRGB 0..1; white where the photo supplies the colour
    normals: np.ndarray
    uvs: np.ndarray
    image: Image.Image
    preview: np.ndarray  # sRGB colour of each vertex, for thumbnails
    outline_match: float
    covered: float  # share of the surface area that shows the photo


def project_photo(
    vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray | None, photo: Image.Image, normals: np.ndarray
) -> Textured | None:
    """Return the textured mesh, or None if the camera cannot be found reliably."""
    rgba = _subject(photo)
    if rgba is None:
        return None
    width, height = rgba.size

    points = normalise(np.asarray(vertices, dtype=np.float64))
    camera, overlap = fit_camera(*surface_samples(points, faces, colors), rgba)
    if overlap < MIN_OUTLINE_MATCH:
        return None

    flat, depth = camera.view(points)
    px = camera.pixels(flat)
    nearest = depth_buffer(px, depth, faces, width, height)

    # A face shows the photo if the camera saw it: facing the camera, in front, inside the outline.
    turned = points @ camera.rotation().T
    a, b, c = (turned[faces[:, i]] for i in range(3))
    face_normal = np.cross(b - a, c - a)
    area = np.linalg.norm(face_normal, axis=1)
    face_normal /= np.maximum(area, 1e-12)[:, None]
    towards = np.array([0, 0, camera.distance]) - (a + b + c) / 3
    towards /= np.linalg.norm(towards, axis=1, keepdims=True)
    facing = (face_normal * towards).sum(axis=1) > 0.2
    # Stay a few pixels inside the outline, where the photo has no background mixed in.
    mask = np.asarray(rgba.getchannel("A").filter(ImageFilter.MinFilter(5))) > 127
    at = np.clip(np.floor(px).astype(np.int64), 0, (width - 1, height - 1))
    in_front = depth <= nearest[at[:, 1], at[:, 0]] + 0.012
    good = in_front & mask[at[:, 1], at[:, 0]]
    seen = facing & good[faces].all(axis=1)
    if not seen.any():
        return None

    # Split the mesh: seen faces get photo coordinates, the rest keep their colours.
    seen_vertices, seen_faces = np.unique(faces[seen], return_inverse=True)
    other_vertices, other_faces = np.unique(faces[~seen], return_inverse=True)
    order = np.concatenate([seen_vertices, other_vertices])
    new_faces = np.concatenate(
        [seen_faces.reshape(-1, 3), other_faces.reshape(-1, 3) + len(seen_vertices)]
    ).astype(np.uint32)

    atlas_height = height + WHITE_ROWS
    atlas = np.full((atlas_height, width, 3), 255, dtype=np.uint8)
    atlas[:height] = _bleed(np.asarray(rgba))
    uvs = np.empty((len(order), 2), dtype=np.float32)
    uvs[: len(seen_vertices)] = px[seen_vertices] / (width, atlas_height)
    uvs[: len(seen_vertices), 1] = np.minimum(uvs[: len(seen_vertices), 1], height / atlas_height)
    uvs[len(seen_vertices):] = (0.5, (height + WHITE_ROWS / 2) / atlas_height)
    uvs = np.clip(uvs, 0, 1)

    shown = np.asarray(atlas)[at[:, 1], at[:, 0]].astype(np.float32) / 255.0
    if colors is None:  # no colours from the model: use the object's typical colour
        typical = np.median(shown[seen_vertices], axis=0)
        model_colors = np.tile(typical, (len(points), 1))
    else:
        model_colors = np.asarray(colors, dtype=np.float32)[:, :3]
    hidden_colors = _match_colors(
        model_colors[other_vertices], points[other_vertices],
        shown[seen_vertices] - model_colors[seen_vertices], points[seen_vertices],
    )
    new_colors = np.ones((len(order), 3), dtype=np.float32)
    new_colors[len(seen_vertices):] = hidden_colors
    preview = np.concatenate([shown[seen_vertices], hidden_colors])

    return Textured(
        vertices=np.asarray(vertices, dtype=np.float32)[order],
        faces=new_faces,
        colors=new_colors,
        normals=normals[order],
        uvs=uvs,
        image=Image.fromarray(atlas, "RGB"),
        preview=preview.astype(np.float32),
        outline_match=float(overlap),
        covered=float(area[seen].sum() / max(area.sum(), 1e-12)),
    )


def sample_texture(image: Image.Image, uvs: np.ndarray) -> np.ndarray:
    """sRGB 0..1 colour at each glTF texture coordinate (origin at the top left)."""
    data = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    height, width = data.shape[:2]
    x = np.clip((uvs[:, 0] * width).astype(np.int64), 0, width - 1)
    y = np.clip((uvs[:, 1] * height).astype(np.int64), 0, height - 1)
    return data[y, x]


def _bilinear(image: np.ndarray, px: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    at = np.clip(px - 0.5, 0, (width - 1.001, height - 1.001))
    x, y = np.floor(at).astype(np.int64).T
    fx, fy = (at - np.floor(at)).T[..., None]
    top = image[y, x] * (1 - fx) + image[y, x + 1] * fx
    bottom = image[y + 1, x] * (1 - fx) + image[y + 1, x + 1] * fx
    return top * (1 - fy) + bottom * fy


def _render(px, depth, faces, uvs, base: Image.Image, width: int, height: int):
    """The textured model as the camera sees it: (colours, which pixels it covers, depths)."""
    nearest = depth_buffer(px, depth, faces, width, height)
    shown = np.zeros((height, width, 3), dtype=np.float32)
    covered = np.zeros((height, width), dtype=bool)
    for face, x, y, weights in _raster(px[faces], width, height):
        corners = faces[face]
        front = (depth[corners] * weights).sum(axis=1) <= nearest[y, x] + 1e-6
        x, y, corners, weights = x[front], y[front], corners[front], weights[front]
        shown[y, x] = sample_texture(base, (uvs[corners] * weights[..., None]).sum(axis=1))
        covered[y, x] = True
    return shown, covered, nearest


def _likeness(view: np.ndarray, covered: np.ndarray, photo: np.ndarray, inside: np.ndarray) -> float:
    """How well the two pictures agree, shrunk first so that small offsets do not matter."""
    step = max(1, max(covered.shape) // 128)
    size = (covered.shape[1] // step, covered.shape[0] // step)

    def shrink(rgb, mask):
        kept = np.where(mask[..., None], rgb, 0.0).astype(np.float32)
        return np.stack([np.asarray(Image.fromarray(kept[..., i], "F").resize(size, Image.BOX)) for i in range(3)], axis=2)

    both = np.asarray(Image.fromarray(((covered & inside) * 1.0).astype(np.float32), "F").resize(size, Image.BOX)) > 0.99
    if both.sum() < 50:
        return 0.0
    return _correlation(shrink(view, covered)[both], shrink(photo, inside)[both])


def _fine_align(view: np.ndarray, covered: np.ndarray, photo: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Where in the photo each pixel of the rendered view really is: (h, w, 2) offsets in x, y.

    A generated shape never matches the photo exactly. Without this, lettering and edges
    would be painted a few pixels off. Uses dense optical flow between the two pictures.
    """
    height, width = covered.shape
    scale = min(1.0, FLOW_SIZE / max(height, width))
    size = (max(16, round(width * scale)), max(16, round(height * scale)))

    def grey(rgb, mask):
        level = rgb.mean(axis=2)
        level = (level - level[mask].mean()) / max(float(level[mask].std()), 1e-3)
        level = np.where(mask, level, 0.0).astype(np.float32)
        return np.asarray(Image.fromarray(level, "F").resize(size, Image.BILINEAR))

    rows, cols = optical_flow_tvl1(grey(view, covered), grey(photo, inside), attachment=8)
    limit = 0.035 * max(size)  # a larger move means the flow latched onto something else
    offsets = []
    for part, full in ((cols, width / size[0]), (rows, height / size[1])):
        part = gaussian_filter(median_filter(np.clip(part, -limit, limit), 5), 1.5).astype(np.float32)
        offsets.append(np.asarray(Image.fromarray(part, "F").resize((width, height), Image.BILINEAR)) * full)
    return np.stack(offsets, axis=2)


@dataclass
class Blended:
    image: Image.Image | None  # the model's texture with the photo on the side it shows; None if skipped
    outline_match: float
    covered: float = 0.0  # share of the used texels that took colour from the photo


def blend_photo(
    vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray, base: Image.Image,
    photo: Image.Image, normals: np.ndarray,
) -> Blended | None:
    """Paint the photo into a model's existing texture, on the surfaces the camera saw.

    Unlike `project_photo`, the mesh and its texture layout are kept. Surfaces the camera
    did not see only have their overall tone moved to the photo's. Returns None if there
    is no outline to match; `image` is None if the camera cannot be found reliably.
    """
    rgba = _subject(photo)
    if rgba is None:
        return None
    points = normalise(np.asarray(vertices, dtype=np.float64))
    camera, overlap = fit_camera(*surface_samples(points, faces, sample_texture(base, uvs)), rgba)
    # Stricter than for TripoSR: this texture is already sharp, and a poor fit would ghost it.
    if overlap < MIN_BLEND_MATCH:
        return Blended(None, float(overlap))

    width, height = rgba.size
    flat, depth = camera.view(points)
    px = camera.pixels(flat)
    view, on_model, nearest = _render(px, depth, faces, uvs, base, width, height)
    turned = points @ camera.rotation().T
    turned_normals = np.asarray(normals, dtype=np.float64) @ camera.rotation().T
    colors = _bleed(np.asarray(rgba)).astype(np.float32)
    mask = np.asarray(rgba.getchannel("A").filter(ImageFilter.MinFilter(5))) > 127
    if _likeness(view, on_model, colors / 255.0, mask) < MIN_BLEND_LIKENESS:
        return Blended(None, float(overlap))
    offsets = _fine_align(view, on_model, colors / 255.0, mask)
    # The generated colours can be darker or warmer than the photo. Move the whole texture
    # to the photo's tone, so the side taken from the photo does not stand out.
    both = on_model & mask
    tone = np.clip(np.median(colors[both] - view[both] * 255.0, axis=0), -30, 30) if both.any() else 0.0

    mode = "RGBA" if "A" in base.getbands() else "RGB"
    texels = np.asarray(base.convert(mode)).copy()
    texels[..., :3] = np.clip(texels[..., :3] + tone, 0, 255).astype(np.uint8)
    atlas_height, atlas_width = texels.shape[:2]
    used = np.zeros((atlas_height, atlas_width), dtype=bool)
    painted = np.zeros((atlas_height, atlas_width), dtype=bool)
    for face, x, y, weights in _raster(uvs[faces] * (atlas_width, atlas_height), atlas_width, atlas_height):
        used[y, x] = True
        corners = faces[face]
        at, z = camera.view((points[corners] * weights[..., None]).sum(axis=1))
        at = camera.pixels(at)
        normal = (turned_normals[corners] * weights[..., None]).sum(axis=1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        towards = np.array([0, 0, camera.distance]) - (turned[corners] * weights[..., None]).sum(axis=1)
        towards /= np.linalg.norm(towards, axis=1, keepdims=True)
        # Fade in from grazing angles, where one photo pixel is smeared over many texels.
        share = np.clip(((normal * towards).sum(axis=1) - 0.2) / 0.35, 0, 1)
        pixel = np.clip(np.floor(at).astype(np.int64), 0, (width - 1, height - 1))
        share[z > nearest[pixel[:, 1], pixel[:, 0]] + 0.012] = 0
        at = at + offsets[pixel[:, 1], pixel[:, 0]]  # the same spot in the photo
        found = np.clip(np.floor(at).astype(np.int64), 0, (width - 1, height - 1))
        share[~mask[found[:, 1], found[:, 0]]] = 0
        take = share > 0
        x, y, share = x[take], y[take], share[take][:, None]
        texels[y, x, :3] = np.round(
            texels[y, x, :3] * (1 - share) + _bilinear(colors, at[take]) * share
        ).astype(np.uint8)
        painted[y, x] = True
    if not painted.any():
        return None

    # Carry new colours a little past each texture island, so no old colour shows at its rim.
    around = np.zeros((atlas_height, atlas_width, 4), dtype=np.uint8)
    around[..., :3] = texels[..., :3]
    around[..., 3] = np.where(used, 255, 0)
    spread = _bleed(around, rounds=4)
    texels[~used, :3] = spread[~used]
    return Blended(
        image=Image.fromarray(texels, mode),
        outline_match=float(overlap),
        covered=float(painted.sum() / max(used.sum(), 1)),
    )
