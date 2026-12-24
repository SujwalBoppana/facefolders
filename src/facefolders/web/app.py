"""Web version: sort photos by face in the browser, with a privacy-first server.

How the data flows (this is what the privacy notice in the page promises, so
keep the two in step):

* The browser keeps the original photos. It sends the server a downscaled
  JPEG copy of each photo (longest side 1600 px by default), one per request.
* The server reads each copy into memory, finds and embeds the faces, and
  drops the image straight away. Images are never written to disk: every
  upload is a raw request body read into memory (not a multipart form, which
  Starlette would spool to a temporary file once it passes 1 MB), and the
  server does not log request bodies.
* The only things kept for a session are face boxes, detection scores and face
  embeddings, held in memory. They are deleted when the browser ends the
  session (after export, on "Delete now", or when the tab closes), or
  automatically after ``ttl_seconds`` of inactivity (30 minutes by default),
  and are lost on any restart.
* Grouping results are sent back as photo ids and boxes. The browser crops the
  face previews from its own originals and builds the folders or ZIP files
  itself, so sorted photos are never sent back over the network.
"""

from __future__ import annotations

import asyncio
import io
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from ..cluster import cluster_faces, match_reference
from ..embedder import Embedder
from ..images import _register_heif

WEB_MAX_PIXELS = 50_000_000

STATIC = Path(__file__).parent / "static"

# Set the page's file types ourselves. Python guesses them from the operating
# system, and many Windows PCs map .js to text/plain in the registry. Browsers
# then refuse to run the page's script (we send nosniff), so nothing works.
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class _StaticFiles(StaticFiles):
    def file_response(self, full_path, stat_result, scope, status_code=200):
        response = super().file_response(full_path, stat_result, scope, status_code)
        media_type = STATIC_TYPES.get(Path(full_path).suffix.lower())
        if media_type:
            response.media_type = media_type
            response.headers["content-type"] = media_type
        return response


@dataclass
class Job:
    created: float
    touched: float
    client: str = ""
    photos: dict[str, list[dict]] = field(default_factory=dict)  # photo id -> faces (bbox, score)
    face_photo: list[str] = field(default_factory=list)  # row -> photo id
    face_box: list[list[float]] = field(default_factory=list)
    face_score: list[float] = field(default_factory=list)
    embeddings: list[np.ndarray] = field(default_factory=list)
    references: dict[str, list[np.ndarray]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


class ClusterRequest(BaseModel):
    threshold: float = Field(0.55, ge=0.1, le=1.5)
    min_photos: int = Field(2, ge=1, le=1000)
    min_score: float = Field(0.6, ge=0.0, le=1.0)
    min_face: float = Field(32.0, ge=0.0, le=2000.0)


class FindRequest(BaseModel):
    threshold: float = Field(0.4, ge=0.0, le=1.0)
    min_score: float = Field(0.6, ge=0.0, le=1.0)
    min_face: float = Field(32.0, ge=0.0, le=2000.0)


@dataclass
class Limits:
    ttl_seconds: int = 30 * 60
    max_jobs: int = 50
    max_photos_per_job: int = 5000
    max_image_bytes: int = 8 * 1024 * 1024
    max_side: int = 1600
    concurrent_inference: int = 0  # photos analysed at once; 0 = one per CPU core
    max_jobs_per_client: int = 3


def _decode(data: bytes, max_side: int) -> np.ndarray:
    _register_heif()
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.width * im.height > WEB_MAX_PIXELS:
                raise ValueError("too many pixels")
            if im.format == "JPEG":
                im.draft("RGB", (max_side, max_side))
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            rgb = np.asarray(im, dtype=np.uint8)
    except Exception as exc:
        raise HTTPException(status_code=415, detail="Not a readable image") from exc
    return np.ascontiguousarray(rgb[:, :, ::-1])


def create_app(embedder: Optional[Embedder] = None, limits: Optional[Limits] = None) -> FastAPI:
    """Build the FastAPI app. ``embedder`` defaults to InsightFace, loaded lazily."""
    lim = limits or Limits()
    jobs: dict[str, Job] = {}
    jobs_lock = threading.Lock()
    if lim.concurrent_inference <= 0:
        from ..embedder import auto_workers

        lim = replace(lim, concurrent_inference=auto_workers())
    model_gate = threading.Semaphore(lim.concurrent_inference)
    state: dict = {"embedder": embedder}

    def get_embedder() -> Embedder:
        if state["embedder"] is None:
            from ..embedder import InsightFaceEmbedder

            state["embedder"] = InsightFaceEmbedder(workers=lim.concurrent_inference)
        return state["embedder"]

    def sweep() -> int:
        cutoff = time.time() - lim.ttl_seconds
        with jobs_lock:
            stale = [k for k, j in jobs.items() if j.touched < cutoff]
            for k in stale:
                del jobs[k]
        return len(stale)

    async def sweeper() -> None:
        while True:
            await asyncio.sleep(min(60, max(1, lim.ttl_seconds // 4)))
            sweep()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        task = asyncio.create_task(sweeper())
        try:
            yield
        finally:
            task.cancel()
            with jobs_lock:
                jobs.clear()

    app = FastAPI(title="facefolders", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.jobs = jobs
    app.state.sweep = sweep
    app.state.limits = lim

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        )
        return response

    def job_or_404(job_id: str) -> Job:
        sweep()  # also enforce the time limit when the background sweeper is paused (e.g. Cloud Run)
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Session not found or expired")
        job.touched = time.time()
        return job

    async def read_image(request: Request) -> bytes:
        declared = request.headers.get("content-length", "")
        if declared and (not declared.isdigit() or int(declared) > lim.max_image_bytes):
            raise HTTPException(status_code=413, detail="Image too large")
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > lim.max_image_bytes:
                raise HTTPException(status_code=413, detail="Image too large")
        if not body:
            raise HTTPException(status_code=400, detail="Empty body")
        return bytes(body)

    def detect(data: bytes) -> list:
        image = _decode(data, lim.max_side)
        with model_gate:
            faces = get_embedder().detect(image)
        del image
        return faces

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True}

    @app.get("/api/privacy")
    def privacy() -> dict:
        return {
            "stores_images": False,
            "writes_images_to_disk": False,
            "keeps_face_data_in_memory_for_seconds": lim.ttl_seconds,
            "max_side_sent_by_browser": lim.max_side,
        }

    @app.post("/api/jobs")
    def new_job(request: Request) -> dict:
        sweep()
        client = request.client.host if request.client else ""
        with jobs_lock:
            if len(jobs) >= lim.max_jobs:
                raise HTTPException(status_code=503, detail="Busy, please try again in a few minutes")
            if sum(1 for j in jobs.values() if j.client == client) >= lim.max_jobs_per_client:
                raise HTTPException(status_code=429, detail="Too many open sessions; finish or delete one first")
            job_id = secrets.token_urlsafe(18)
            now = time.time()
            jobs[job_id] = Job(created=now, touched=now, client=client)
        return {
            "job": job_id,
            "ttl_seconds": lim.ttl_seconds,
            "max_side": lim.max_side,
            "parallel": lim.concurrent_inference,  # the page sends this many photos at once (plus a little)
        }

    @app.put("/api/jobs/{job_id}/photos/{photo_id}")
    async def add_photo(job_id: str, photo_id: str, request: Request) -> dict:
        job = job_or_404(job_id)
        if len(photo_id) > 64:
            raise HTTPException(status_code=400, detail="Bad photo id")
        if len(job.photos) >= lim.max_photos_per_job and photo_id not in job.photos:
            raise HTTPException(status_code=413, detail="Too many photos in one session")
        data = await read_image(request)
        faces = await asyncio.to_thread(detect, data)
        del data
        out = []
        with job.lock:
            if photo_id in job.photos:  # re-upload: drop the old faces
                _remove_photo(job, photo_id)
            for f in faces:
                box = [round(float(v), 1) for v in f.bbox]
                job.face_photo.append(photo_id)
                job.face_box.append(box)
                job.face_score.append(float(f.score))
                job.embeddings.append(np.asarray(f.embedding, dtype=np.float32))
                out.append({"bbox": box, "score": round(float(f.score), 3)})
            job.photos[photo_id] = out
        return {"photo": photo_id, "faces": out}

    @app.put("/api/jobs/{job_id}/references/{name}")
    async def add_reference(job_id: str, name: str, request: Request) -> dict:
        job = job_or_404(job_id)
        name = name.strip()[:60]
        if not name:
            raise HTTPException(status_code=400, detail="Name required")
        data = await read_image(request)
        faces = await asyncio.to_thread(detect, data)
        del data
        if not faces:
            return {"name": name, "ok": False, "detail": "No face found in this reference photo"}
        best = max(faces, key=lambda f: f.size)
        with job.lock:
            job.references.setdefault(name, []).append(np.asarray(best.embedding, dtype=np.float32))
        return {"name": name, "ok": True, "faces_in_photo": len(faces)}

    def _kept_rows(job: Job, min_score: float, min_face: float) -> list[int]:
        keep = []
        for i, (box, score) in enumerate(zip(job.face_box, job.face_score, strict=True)):
            size = min(box[2] - box[0], box[3] - box[1])
            if score >= min_score and size >= min_face:
                keep.append(i)
        return keep

    def _face_ref(job: Job, i: int) -> dict:
        return {"photo": job.face_photo[i], "bbox": job.face_box[i], "score": round(job.face_score[i], 3)}

    @app.post("/api/jobs/{job_id}/cluster")
    def cluster(job_id: str, req: ClusterRequest) -> dict:
        job = job_or_404(job_id)
        with job.lock:
            rows = _kept_rows(job, req.min_score, req.min_face)
            emb = np.stack([job.embeddings[i] for i in rows]) if rows else np.zeros((0, 512), np.float32)
            photos_of = [job.face_photo[i] for i in rows]
            people, _labels = cluster_faces(emb, photos_of, threshold=req.threshold, min_photos=req.min_photos)
            groups = []
            assigned: set[str] = set()
            for p in people:
                face_rows = [rows[k] for k in p.face_ids]
                best = sorted(face_rows, key=lambda i: -job.face_score[i])[:6]
                groups.append(
                    {"id": p.name, "photos": p.photos, "faces": [_face_ref(job, i) for i in best]}
                )
                assigned.update(p.photos)
            with_faces = set(photos_of)
            all_photos = set(job.photos)
        return {
            "people": groups,
            "unknown": sorted(with_faces - assigned),
            "no_faces": sorted(all_photos - with_faces),
        }

    @app.post("/api/jobs/{job_id}/find")
    def find(job_id: str, req: FindRequest) -> dict:
        job = job_or_404(job_id)
        with job.lock:
            if not job.references:
                raise HTTPException(status_code=400, detail="Add at least one reference photo first")
            rows = _kept_rows(job, req.min_score, req.min_face)
            emb = np.stack([job.embeddings[i] for i in rows]) if rows else np.zeros((0, 512), np.float32)
            groups = []
            for name, refs in job.references.items():
                matches = match_reference(emb, np.stack(refs), threshold=req.threshold)
                best_per_photo: dict[str, float] = {}
                face_rows = []
                for m in matches:
                    i = rows[m.face_id]
                    face_rows.append(i)
                    photo = job.face_photo[i]
                    best_per_photo[photo] = max(best_per_photo.get(photo, -1.0), m.similarity)
                top = sorted(face_rows, key=lambda i: -job.face_score[i])[:6]
                groups.append(
                    {
                        "id": name,
                        "photos": sorted(best_per_photo),
                        "similarity": {k: round(v, 3) for k, v in best_per_photo.items()},
                        "faces": [_face_ref(job, i) for i in top],
                    }
                )
        return {"people": groups}

    def end(job_id: str) -> dict:
        with jobs_lock:
            existed = jobs.pop(job_id, None) is not None
        return {"deleted": existed}

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict:
        return end(job_id)

    @app.post("/api/jobs/{job_id}/delete")  # for navigator.sendBeacon on tab close
    def delete_job_beacon(job_id: str) -> dict:
        return end(job_id)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html", media_type=STATIC_TYPES[".html"])

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    app.mount("/static", _StaticFiles(directory=STATIC), name="static")
    return app


def _remove_photo(job: Job, photo_id: str) -> None:
    keep = [i for i, p in enumerate(job.face_photo) if p != photo_id]
    job.face_photo = [job.face_photo[i] for i in keep]
    job.face_box = [job.face_box[i] for i in keep]
    job.face_score = [job.face_score[i] for i in keep]
    job.embeddings = [job.embeddings[i] for i in keep]
    job.photos.pop(photo_id, None)
