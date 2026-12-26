"""The GPU worker: one process, one loaded model, one generation at a time."""

from __future__ import annotations

import logging
import os
import threading
import time
import traceback
from typing import Any, Callable

from PIL import Image

from . import meshio, texture
from .config import PRESETS, Settings, apply_cache_env
from .db import Store
from .engine import EngineUnavailable, OutOfMemory, TripoSREngine
from .images import frame_on_grey, has_transparency

log = logging.getLogger("model3d.worker")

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


def process_job(store: Store, engine, job: dict[str, Any], remove_background: Callable | None = None) -> None:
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
        if job["remove_background"] and not has_transparency(image):
            image = timed("removing_background", lambda: remove_background(image))
            image.save(directory / "cutout.png")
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
            counts = meshio.validate_glb(data)
            partial = directory / "model.glb.part"
            partial.write_bytes(data)
            partial.replace(directory / "model.glb")
            (directory / "thumb.png").write_bytes(meshio.thumbnail(*drawn))
            return counts, len(data)

        (vertex_count, triangle_count), size = timed("exporting", export)
        stats = {"seconds": timings, "glb_bytes": size, "peak_vram_mb": engine.peak_memory_mb()}
        stats["photo_outline_match"] = round(textured.outline_match, 3) if textured else None
        store.update(
            job_id, state="ready", stage="ready", preset_used=preset.name, finished_at=time.time(),
            vertices=vertex_count, triangles=triangle_count, stats=stats, error=None,
        )
    except OutOfMemory:
        _fail(store, job_id, OOM_MESSAGE)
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
