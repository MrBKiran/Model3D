"""HTTP API. Validates input and reads job state; it never loads a model itself."""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from io import BytesIO
from multiprocessing import get_context
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import cutout
from .config import (
    FIGURE,
    FULL_3D,
    MAX_IMAGE_PIXELS,
    MAX_PENDING_JOBS,
    MAX_UPLOAD_BYTES,
    PRESETS,
    Settings,
    apply_cache_env,
)
from .db import LOCAL_OWNER, Store
from .images import UploadError, decode_upload
from .hunyuan import SETUP_HINT as FIGURE_SETUP_HINT
from .hunyuan import Hunyuan
from .trellis import SETUP_HINT, Trellis

LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "::1"}
JOB_ID = re.compile(r"[0-9a-f]{32}")
REQUEST_KEY = re.compile(r"[A-Za-z0-9_-]{8,80}")


class Rename(BaseModel):
    name: str


def clean_name(value: str, fallback: str = "Untitled model") -> str:
    value = "".join(c for c in value if unicodedata.category(c)[0] != "C").strip()
    return value[:80] or fallback


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    apply_cache_env(settings)
    store = Store(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Background-removal previews run in one separate process, outside the web server.
        app.state.cutouts = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
        yield
        app.state.cutouts.shutdown(cancel_futures=True)

    app = FastAPI(title="Model3D Studio", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    allowed_hosts = LOCAL_HOSTNAMES | set(settings.allowed_hosts)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # The Host check stops DNS rebinding; the Origin check stops other websites calling us.
        host = request.headers.get("host", "")
        if urlsplit(f"//{host}").hostname not in allowed_hosts:
            return JSONResponse({"detail": "Unknown host."}, status_code=400)
        origin = request.headers.get("origin")
        if origin is not None and urlsplit(origin).netloc != host:
            return JSONResponse({"detail": "Requests from other sites are not allowed."}, status_code=403)
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_UPLOAD_BYTES + 64 * 1024:
            return JSONResponse({"detail": "That file is over 10 MB."}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(UploadError)
    async def upload_error(_: Request, error: UploadError):
        return JSONResponse({"detail": error.message}, status_code=error.status)

    def owned(job_id: str) -> dict:
        job = store.get(job_id, LOCAL_OWNER) if JOB_ID.fullmatch(job_id) else None
        if job is None or job["delete_requested"]:
            raise HTTPException(404, "That model does not exist.")
        return job

    def view(job: dict) -> dict:
        directory = settings.job_dir(job["id"])
        base = f"/api/jobs/{job['id']}"
        stats = json.loads(job["stats"]) if job["stats"] else None
        assets = {
            key: f"{base}/{key}"
            for key, filename in (("input", "input.png"), ("cutout", "cutout.png"), ("thumbnail", "thumb.png"))
            if (directory / filename).is_file()
        }
        if job["state"] == "ready" and (directory / "model.glb").is_file():
            assets["model"] = f"{base}/model"
        return {
            "id": job["id"],
            "name": job["name"],
            "state": job["state"],
            "stage": job["stage"],
            "queue_position": store.queue_position(job),
            "error": job["error"],
            "preset": job["preset"],
            "preset_used": job["preset_used"],
            "created_at": job["created_at"],
            "finished_at": job["finished_at"],
            "vertices": job["vertices"],
            "triangles": job["triangles"],
            "stats": stats,
            "assets": assets,
        }

    @app.get("/api/health")
    def health():
        worker = store.worker_status()
        return {
            "app": "model3d-studio",
            "worker": worker,
            "engines": [worker["engine"]] if worker.get("engine") and worker["state"] != "offline" else [],
            "queue_length": store.pending_count(),
            "full_3d": Trellis(settings).available(),
            "figure": Hunyuan(settings).available(),
            "limits": {
                "max_upload_bytes": MAX_UPLOAD_BYTES,
                "max_image_pixels": MAX_IMAGE_PIXELS,
                "max_pending_jobs": MAX_PENDING_JOBS,
            },
        }

    async def read_upload(upload: UploadFile) -> bytes:
        return await upload.read(MAX_UPLOAD_BYTES + 1)

    @app.post("/api/cutout")
    async def preview_cutout(request: Request, image: UploadFile = File(...)):
        picture = decode_upload(await read_upload(image))
        png = BytesIO()
        picture.save(png, "PNG")
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(request.app.state.cutouts, cutout.cutout_png, png.getvalue())
        except cutout.CutoutUnavailable as error:
            raise HTTPException(503, str(error)) from None
        except BrokenProcessPool:
            request.app.state.cutouts = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
            raise HTTPException(500, "Background removal stopped unexpectedly. Please try again.") from None
        return Response(result, media_type="image/png")

    @app.post("/api/jobs", status_code=202)
    async def create_job(
        image: UploadFile = File(...),
        preset: str = Form("standard"),
        remove_background: bool = Form(True),
        request_key: str = Form(...),
        name: str = Form(""),
    ):
        if preset not in PRESETS and preset not in (FULL_3D, FIGURE):
            raise HTTPException(422, "Unknown quality preset.")
        if preset == FULL_3D and not Trellis(settings).available():
            raise HTTPException(422, SETUP_HINT)
        if preset == FIGURE and not Hunyuan(settings).available():
            raise HTTPException(422, FIGURE_SETUP_HINT)
        if not REQUEST_KEY.fullmatch(request_key):
            raise HTTPException(422, "Invalid request key.")
        existing = store.find_by_key(LOCAL_OWNER, request_key)
        if existing:
            return {"id": existing["id"]}
        picture = decode_upload(await read_upload(image))
        if store.pending_count() >= MAX_PENDING_JOBS:
            raise HTTPException(429, "The queue is full. Wait for a model to finish.")
        job_id = store.new_id()
        directory = settings.job_dir(job_id)
        directory.mkdir(parents=True)
        # Stored under a random id; the uploaded filename is never used as a path.
        picture.save(directory / "input.png", "PNG")
        stem = (image.filename or "").replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
        stored_id, created = store.create(
            job_id, LOCAL_OWNER, request_key, clean_name(name or stem), preset, remove_background
        )
        if not created:
            store.remove_files(job_id)
        return {"id": stored_id}

    @app.get("/api/models")
    def list_models(q: str = Query("", max_length=80), limit: int = Query(60, ge=1, le=200), offset: int = Query(0, ge=0)):
        jobs, total = store.list(LOCAL_OWNER, q.strip(), limit, offset)
        return {"items": [view(j) for j in jobs], "total": total}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        return view(owned(job_id))

    def asset(job_id: str, filename: str, media_type: str, download_name: str | None = None):
        owned(job_id)
        path = settings.job_dir(job_id) / filename
        if not path.is_file():
            raise HTTPException(404, "That file is not available.")
        headers = {"Cache-Control": "private, no-cache"}
        return FileResponse(path, media_type=media_type, filename=download_name, headers=headers)

    @app.get("/api/jobs/{job_id}/model")
    def get_model(job_id: str, download: bool = False):
        job = owned(job_id)
        if job["state"] != "ready":
            raise HTTPException(409, "This model is not ready yet.")
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", job["name"]).strip("-") or "model"
        return asset(job_id, "model.glb", "model/gltf-binary", f"{slug}.glb" if download else None)

    @app.get("/api/jobs/{job_id}/thumbnail")
    def get_thumbnail(job_id: str):
        return asset(job_id, "thumb.png", "image/png")

    @app.get("/api/jobs/{job_id}/input")
    def get_input(job_id: str):
        return asset(job_id, "input.png", "image/png")

    @app.get("/api/jobs/{job_id}/cutout")
    def get_cutout(job_id: str):
        return asset(job_id, "cutout.png", "image/png")

    @app.patch("/api/jobs/{job_id}")
    def rename(job_id: str, body: Rename):
        owned(job_id)
        store.rename(job_id, LOCAL_OWNER, clean_name(body.name))
        return view(owned(job_id))

    @app.delete("/api/jobs/{job_id}")
    def delete(job_id: str):
        owned(job_id)
        return {"result": store.delete(job_id, LOCAL_OWNER)}

    if settings.frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")
    return app
