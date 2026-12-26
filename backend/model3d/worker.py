"""The GPU worker: one process, one loaded model, one generation at a time."""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
import traceback
from typing import Any, Callable

from PIL import Image

from . import meshio, texture
from .config import FIGURE, FULL_3D, PRESETS, Settings, apply_cache_env
from .db import Store
from .engine import EngineUnavailable, OutOfMemory, TripoSREngine
from .hunyuan import Hunyuan
from .images import frame_on_grey, has_transparency
from .trellis import Trellis

log = logging.getLogger("model3d.worker")

MIN_FINE_MATCH = 0.9  # below this the photo would sit visibly off the Full 3D shape
FULL_OOM_MESSAGE = (
    "The GPU ran out of memory in Full 3D. Close other GPU apps and try again, or use Standard. "
    "Your photo was kept."
)
FIGURE_OOM_MESSAGE = (
    "This computer ran out of memory making the figure. Close other apps and try again. Your photo was kept."
)
OOM_MESSAGE = (
    "The GPU ran out of memory, even with the Draft preset. Close other GPU apps and try again. "
    "Your photo was kept."
)


class Status:
    """Publishes the worker's state on a heartbeat, so a long generation still looks alive."""

    def __init__(self, store: Store):
        self.store = store
        self.payload: dict[str, Any] = {"state": "loading", "detail": "Loading the model…"}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, daemon=True)

    def start(self) -> None:
        self._publish()
        self._thread.start()

    def set(self, **changes: Any) -> None:
        with self._lock:
            self.payload.update(changes)
        self._publish()

    def stop(self) -> None:
        self._stop.set()

    def _publish(self) -> None:
        with self._lock:
            payload = {**self.payload, "pid": os.getpid()}
        try:
            self.store.set_worker_status(payload)
        except Exception:  # a busy database must not kill the worker
            log.warning("Could not write the worker status", exc_info=True)

    def _beat(self) -> None:
        while not self._stop.wait(2.0):
            self._publish()


def build_full_3d(
    full: Trellis, image: Image.Image, directory, timed, seed: int
) -> tuple[bytes, tuple, float | None, bool, int]:
    """Every side of the object from TRELLIS.2, keeping as much fine detail as we can.

    Returns (GLB bytes, (vertices, faces, colours) for the thumbnail, outline match, whether
    the photo was laid on, the resolution used).
    """
    subject, raw = directory / "full_input.png", directory / "full.glb"
    image.save(subject)
    resolutions = full.resolutions()
    for attempt, resolution in enumerate(resolutions):
        try:
            timed(
                "generating_all_sides",
                lambda: full.generate(subject, raw, directory / "trellis.log", seed, resolution),
            )
            break
        except OutOfMemory:
            log.warning("Out of GPU memory at resolution %d", resolution)
            if attempt == len(resolutions) - 1:
                raise
    data = raw.read_bytes()

    def keep_detail():
        try:
            from . import detail  # inside: an install without its package must still run

            coarse = meshio.read_textured_glb(data)
            return None if coarse is None else detail.from_raw(raw.with_suffix(".ply"), coarse[0])
        except Exception:  # without it the program's own smaller model still stands
            log.warning("The full 3D model keeps the program's own mesh\n%s", traceback.format_exc())
            return None

    mesh = timed("keeping_detail", keep_detail) if raw.with_suffix(".ply").is_file() else None
    if mesh:
        vertices, faces, colors = mesh
        normals = meshio.vertex_normals(vertices, faces)

        def add_photo_to_mesh():
            try:
                return texture.project_photo(vertices, faces, colors, image, normals, MIN_FINE_MATCH)
            except Exception:
                log.warning("The full 3D model keeps its own colours\n%s", traceback.format_exc())
                return None

        shown = timed("adding_photo_detail", add_photo_to_mesh)
        # A few triangles of the raw mesh may still face inwards: draw both sides.
        if shown:
            glb = meshio.write_glb(
                shown.vertices, shown.faces, shown.colors, shown.normals, shown.uvs, shown.image, double_sided=True
            )
            drawn, match = (shown.vertices, shown.faces, shown.preview), shown.outline_match
        else:
            glb = meshio.write_glb(vertices, faces, colors, normals, double_sided=True)
            drawn, match = (vertices, faces, colors), None
        raw.unlink()
        return glb, drawn, match, bool(shown), resolution

    def add_photo_detail():
        try:
            model = meshio.read_textured_glb(data)
            if model is None:
                return data, None
            vertices, faces, uvs, base = model
            normals = meshio.vertex_normals(vertices, faces)
            blended = texture.blend_photo(vertices, faces, uvs, base, image, normals)
            if blended is None:
                log.info("Photo detail skipped: the camera could not be matched closely enough")
                return data, None
            return meshio.replace_base_color(data, blended.image), blended.outline_match
        except Exception:  # an extra: without it the model keeps the generated texture
            log.warning("The full 3D model keeps its own texture\n%s", traceback.format_exc())
            return data, None

    generated = data
    data, match = timed("adding_photo_detail", add_photo_detail)
    model = meshio.read_textured_glb(data)
    if model is None:
        raise ValueError("Full 3D produced a model without a texture. Its log is in the job's folder.")
    vertices, faces, uvs, base = model
    raw.unlink()
    return data, (vertices, faces, texture.sample_texture(base, uvs)), match, data != generated, resolution


def process_job(
    store: Store, engine, job: dict[str, Any], remove_background: Callable | None = None, full: Trellis | None = None,
    hunyuan: Hunyuan | None = None,
) -> None:
    """Turn one claimed job into model.glb, or mark it failed. Never raises."""
    if remove_background is None:
        from .cutout import remove_background
    job_id = job["id"]
    directory = store.settings.job_dir(job_id)
    timings: dict[str, float] = {}

    def stage(name: str) -> None:
        store.update(job_id, stage=name)

    def timed(name: str, work):
        stage(name)
        started = time.perf_counter()
        result = work()
        timings[name] = round(timings.get(name, 0) + time.perf_counter() - started, 3)
        return result

    try:
        with Image.open(directory / "input.png") as source:
            image = source.copy()
        # Background removal happens at most once: never on an already isolated image.
        # Full 3D and Figure cannot work with a background: they would model the whole rectangle.
        if (job["remove_background"] or job["preset"] in (FULL_3D, FIGURE)) and not has_transparency(image):
            image = timed("removing_background", lambda: remove_background(image))
            image.save(directory / "cutout.png")

        def save(data: bytes, drawn: tuple):
            counts = meshio.validate_glb(data)
            partial = directory / "model.glb.part"
            partial.write_bytes(data)
            partial.replace(directory / "model.glb")
            (directory / "thumb.png").write_bytes(meshio.thumbnail(*drawn))
            return counts, len(data)

        def finish(saved, preset_used: str, peak_vram_mb: int | None, outline_match: float | None, **extra):
            (vertex_count, triangle_count), size = saved
            stats = {"seconds": timings, "glb_bytes": size, "peak_vram_mb": peak_vram_mb, **extra}
            stats["photo_outline_match"] = None if outline_match is None else round(outline_match, 3)
            store.update(
                job_id, state="ready", stage="ready", preset_used=preset_used, finished_at=time.time(),
                vertices=vertex_count, triangles=triangle_count, stats=stats, error=None,
            )

        if job["preset"] == FIGURE:
            from . import figure  # inside: it needs packages the other presets do not

            seed = secrets.randbelow(2**31)
            data, drawn, match, added = figure.build_figure(
                hunyuan or Hunyuan(store.settings), engine, image, directory, timed, seed
            )
            saved = timed("exporting", lambda: save(data, drawn))
            finish(saved, FIGURE, None, match, seed=seed, photo_detail=added)
            return

        if job["preset"] == FULL_3D:
            seed = secrets.randbelow(2**31)  # a new one each time, so trying again differs
            engine.offload()  # the other program needs all of the GPU memory
            try:
                data, drawn, match, added, resolution = build_full_3d(
                    full or Trellis(store.settings), image, directory, timed, seed
                )
            finally:
                engine.restore()
            saved = timed("exporting", lambda: save(data, drawn))
            finish(saved, FULL_3D, None, match, seed=seed, photo_detail=added, resolution=resolution)
            return

        framed = frame_on_grey(image)

        engine.reset_peak_memory()
        presets = [PRESETS[job["preset"]]]
        if job["preset"] != "draft":
            presets.append(PRESETS["draft"])
        for attempt, preset in enumerate(presets):
            try:
                codes = timed("reconstructing", lambda: engine.reconstruct(framed))
                vertices, faces, colors = timed("extracting_mesh", lambda: engine.extract(codes, preset))
                break
            except OutOfMemory:
                log.warning("Out of GPU memory with the %s preset", preset.name)
                if attempt == len(presets) - 1:
                    raise
            # Outside the except block: its traceback no longer keeps the failed tensors alive.
            codes = None
            engine.release()

        def add_photo_detail():
            try:
                return texture.project_photo(vertices, faces, colors, image, meshio.vertex_normals(vertices, faces))
            except Exception:  # an extra: without it the model keeps the network's colours
                log.warning("Job %s keeps plain colours\n%s", job_id, traceback.format_exc())
                return None

        # Only a cut-out photo has an outline to line the model up with.
        textured = timed("adding_photo_detail", add_photo_detail) if has_transparency(image) else None

        def export():
            if textured:
                data = meshio.write_glb(
                    textured.vertices, textured.faces, textured.colors,
                    textured.normals, textured.uvs, textured.image,
                )
                drawn = (textured.vertices, textured.faces, textured.preview)
            else:
                data = meshio.write_glb(vertices, faces, colors)
                drawn = (vertices, faces, colors)
            return save(data, drawn)

        saved = timed("exporting", export)
        finish(saved, preset.name, engine.peak_memory_mb(), textured.outline_match if textured else None)
    except OutOfMemory:
        messages = {FULL_3D: FULL_OOM_MESSAGE, FIGURE: FIGURE_OOM_MESSAGE}
        _fail(store, job_id, messages.get(job["preset"], OOM_MESSAGE))
    except ValueError as error:  # messages raised for the user, such as "no subject found"
        log.warning("Job %s failed: %s", job_id, error)
        _fail(store, job_id, str(error))
    except Exception as error:
        log.error("Job %s failed\n%s", job_id, traceback.format_exc())
        _fail(store, job_id, f"Generation failed ({type(error).__name__}). The worker log has details.")
    finally:
        codes = None  # noqa: F841 - drop GPU tensors before releasing the cache
        engine.release()
        store.finish(job_id)


def _fail(store: Store, job_id: str, message: str) -> None:
    store.update(job_id, state="failed", stage="failed", error=message, finished_at=time.time())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    apply_cache_env(settings)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # setup downloads everything; generation stays offline
    store = Store(settings)

    other = store.worker_status(stale_after=6.0)
    if other.get("state") != "offline" and other.get("pid") != os.getpid():
        raise SystemExit("Another GPU worker is already running.")

    status = Status(store)
    status.start()
    store.recover_interrupted()

    engine = None
    while engine is None:
        try:
            engine = TripoSREngine(settings)
        except EngineUnavailable as error:
            log.error("%s", error)
            status.set(state="setup_required", detail=str(error))
        except Exception as error:
            log.error("Could not load the model\n%s", traceback.format_exc())
            status.set(state="setup_required", detail=f"Could not load the model: {error}")
        if engine is None:
            time.sleep(30)

    info = engine.info()
    log.info("Model ready on %s", info.get("gpu") or info["device"])
    status.set(state="ready", detail="", engine=engine.name, **info)
    while True:
        job = store.claim_next()
        if job is None:
            time.sleep(0.5)
            continue
        status.set(state="busy")
        process_job(store, engine, job)
        status.set(state="ready")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
