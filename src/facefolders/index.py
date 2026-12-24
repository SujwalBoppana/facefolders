"""Scan a photo folder into a cached face index.

Detection and embedding are the slow part (roughly 0.2-0.5 s per photo on a
laptop CPU), so results are cached per photo, keyed by file size and
modification time. Re-running with a different threshold, or after adding a
few photos, only processes what changed. The cache lives outside the photo
folder so the photos are never touched.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

from .embedder import Embedder
from .images import find_images, load_image

CACHE_VERSION = 2

ProgressFn = Callable[[int, int, str], None]


@dataclass
class FaceRecord:
    """Metadata for one detected face; its embedding is the matching row."""

    photo: str  # path relative to the scanned folder, with "/" separators
    bbox: tuple[float, float, float, float]
    score: float

    @property
    def size(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float(min(x2 - x1, y2 - y1))


@dataclass
class FaceIndex:
    """Every face in a folder, with embeddings stacked in one matrix."""

    root: Path
    photos: list[str]
    faces: list[FaceRecord]
    embeddings: np.ndarray
    errors: dict[str, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.faces)

    def filter(self, min_score: float = 0.0, min_size: float = 0.0) -> FaceIndex:
        """Drop low-confidence or tiny faces (e.g. strangers far in the background)."""
        keep = [
            i
            for i, f in enumerate(self.faces)
            if f.score >= min_score and f.size >= min_size
        ]
        emb = self.embeddings[keep] if keep else self.embeddings[:0]
        return FaceIndex(
            root=self.root,
            photos=list(self.photos),
            faces=[self.faces[i] for i in keep],
            embeddings=emb,
            errors=dict(self.errors),
        )

    def photos_with_faces(self) -> set[str]:
        return {f.photo for f in self.faces}


@dataclass
class ScanStats:
    total: int = 0
    processed: int = 0
    cached: int = 0
    failed: int = 0
    faces: int = 0


def default_cache_dir(root: Path) -> Path:
    """A per-folder cache under the user's cache directory."""
    base = os.environ.get("FACEFOLDERS_CACHE")
    if base:
        base_path = Path(base)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        base_path = Path(xdg) if xdg else Path.home() / ".cache"
        base_path = base_path / "facefolders"
    # Only names the cache folder; not used for security.
    digest = hashlib.sha1(str(Path(root).resolve()).encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    return base_path / digest


class _Cache:
    """photo -> {size, mtime_ns, faces: [{bbox, score, emb}]} persisted as JSON + .npy."""

    def __init__(self, directory: Path, signature: dict) -> None:
        self.directory = Path(directory)
        self.signature = signature
        self.entries: dict[str, dict] = {}
        self._load()

    @property
    def _json(self) -> Path:
        return self.directory / "index.json"

    @property
    def _npy(self) -> Path:
        return self.directory / "embeddings.npy"

    def _load(self) -> None:
        if not (self._json.exists() and self._npy.exists()):
            return
        try:
            data = json.loads(self._json.read_text("utf-8"))
            if data.get("signature") != self.signature:
                return  # different model or settings: start fresh
            matrix = np.load(self._npy)
            for rel, entry in data["photos"].items():
                for face in entry.get("faces", []):
                    face["emb"] = matrix[face.pop("row")]
                self.entries[rel] = entry
        except (OSError, ValueError, KeyError, IndexError):
            self.entries = {}

    def lookup(self, rel: str, stat: os.stat_result) -> Optional[dict]:
        entry = self.entries.get(rel)
        if entry and entry["size"] == stat.st_size and entry["mtime_ns"] == stat.st_mtime_ns:
            return entry
        return None

    def put(self, rel: str, stat: os.stat_result, faces: list[dict], error: str | None) -> None:
        entry: dict = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "faces": faces}
        if error:
            entry["error"] = error
        self.entries[rel] = entry

    def prune(self, keep: Iterable[str]) -> None:
        keep_set = set(keep)
        for rel in list(self.entries):
            if rel not in keep_set:
                del self.entries[rel]

    def save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        rows: list[np.ndarray] = []
        photos: dict[str, dict] = {}
        for rel, entry in self.entries.items():
            faces_out = []
            for face in entry.get("faces", []):
                faces_out.append({"bbox": face["bbox"], "score": face["score"], "row": len(rows)})
                rows.append(face["emb"])
            out = {k: v for k, v in entry.items() if k != "faces"}
            out["faces"] = faces_out
            photos[rel] = out
        dim = rows[0].shape[0] if rows else 0
        matrix = np.stack(rows).astype(np.float32) if rows else np.zeros((0, dim), np.float32)
        _atomic_write(self._npy, lambda fh: np.save(fh, matrix))
        payload = json.dumps({"signature": self.signature, "photos": photos})
        _atomic_write(self._json, lambda fh: fh.write(payload.encode("utf-8")))


def _atomic_write(path: Path, writer: Callable) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            writer(fh)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def scan_folder(
    root: Path,
    embedder: Embedder,
    cache_dir: Path | None = None,
    max_side: int = 1600,
    exclude: Iterable[Path] = (),
    recursive: bool = True,
    workers: int = 0,
    save_every: int = 50,
    progress: ProgressFn | None = None,
) -> tuple[FaceIndex, ScanStats]:
    """Detect and embed every face under ``root``, reusing cached results.

    ``workers`` photos are processed at once (0: the embedder's ``workers``,
    or 1). ``progress(done, total, photo)`` is called after each photo. Results are
    saved every ``save_every`` photos, so an interrupted scan resumes where it
    stopped.
    """
    root = Path(root).resolve()
    paths = find_images(root, recursive=recursive, exclude=exclude)
    rels = [p.relative_to(root).as_posix() for p in paths]
    signature = {"version": CACHE_VERSION, "embedder": embedder.name, "max_side": max_side}
    cache = _Cache(cache_dir or default_cache_dir(root), signature)
    cache.prune(rels)

    stats = ScanStats(total=len(paths))
    todo: list[tuple[Path, str, os.stat_result]] = []
    done = 0
    for path, rel in zip(paths, rels, strict=True):
        st = path.stat()
        if cache.lookup(rel, st) is not None:
            stats.cached += 1
            done += 1
            if progress:
                progress(done, stats.total, rel)
        else:
            todo.append((path, rel, st))

    def _process(item):
        """Open one photo and find its faces. Runs in a worker thread."""
        path = item[0]
        try:
            image = load_image(path, max_side=max_side)
        except Exception as exc:  # unreadable or corrupt file
            return [], f"{type(exc).__name__}: {exc}"
        try:
            found = embedder.detect(image)
        except Exception as exc:
            return [], f"{type(exc).__name__}: {exc}"
        faces = [
            {
                "bbox": [round(float(v), 1) for v in f.bbox],
                "score": round(float(f.score), 4),
                "emb": np.asarray(f.embedding, dtype=np.float32),
            }
            for f in found
        ]
        return faces, None

    if workers <= 0:
        workers = int(getattr(embedder, "workers", 1) or 1)
    since_save = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Several photos are opened and searched at once. Results are taken in
        # order, and only a few photos are in flight, so memory stays low.
        pending: deque = deque()
        it = iter(todo)
        for item in it:
            pending.append((item, pool.submit(_process, item)))
            if len(pending) >= workers * 2:
                break
        while pending:
            (path, rel, st), fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, pool.submit(_process, nxt)))
            faces, error = fut.result()
            if error:
                stats.failed += 1
            else:
                stats.processed += 1
            cache.put(rel, st, faces, error)
            done += 1
            since_save += 1
            if progress:
                progress(done, stats.total, rel)
            if since_save >= save_every:
                cache.save()
                since_save = 0

    cache.save()
    index = _build_index(root, rels, cache)
    stats.faces = len(index.faces)
    return index, stats


def _build_index(root: Path, rels: list[str], cache: _Cache) -> FaceIndex:
    faces: list[FaceRecord] = []
    rows: list[np.ndarray] = []
    errors: dict[str, str] = {}
    for rel in rels:
        entry = cache.entries.get(rel)
        if entry is None:
            continue
        if entry.get("error"):
            errors[rel] = entry["error"]
        for face in entry.get("faces", []):
            faces.append(FaceRecord(photo=rel, bbox=tuple(face["bbox"]), score=face["score"]))
            rows.append(face["emb"])
    dim = rows[0].shape[0] if rows else 0
    emb = np.stack(rows).astype(np.float32) if rows else np.zeros((0, dim), np.float32)
    return FaceIndex(root=root, photos=rels, faces=faces, embeddings=emb, errors=errors)
