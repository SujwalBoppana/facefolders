"""High-level API: sort a folder by everyone in it, or find chosen people.

Both the CLI and any future web or server front end call these two functions.

>>> from facefolders import sort_by_people, find_people, InsightFaceEmbedder
>>> emb = InsightFaceEmbedder()
>>> sort_by_people("Trip", "Trip-sorted", emb)            # doctest: +SKIP
>>> find_people("Trip", "Me", emb, {"me": ["me.jpg"]})     # doctest: +SKIP
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .cluster import Person, cluster_faces, match_reference
from .embedder import Embedder
from .images import load_image
from .index import FaceIndex, ProgressFn, ScanStats, scan_folder
from .organize import CopyOp, execute, plan_copies, write_manifest, write_previews, write_report

UNKNOWN = "_unknown"
NO_FACES = "_no_faces"


@dataclass
class Settings:
    """Knobs shared by both modes. Defaults suit typical phone photos."""

    max_side: int = 1600  # photos are downscaled to this before detection
    min_score: float = 0.6  # detector confidence
    min_face: float = 32.0  # ignore faces smaller than this (px, after downscale)
    cache_dir: Path | None = None
    workers: int = 0  # photos processed at once; 0 = what the embedder was set up for
    recursive: bool = True
    link: bool = False  # hard-link instead of copy where possible
    dry_run: bool = False
    previews: bool = True


@dataclass
class Result:
    scan: ScanStats
    groups: dict[str, list[str]]  # group name -> photos (relative paths)
    ops: list[CopyOp]
    written: int
    skipped: int
    out: Path
    people: list[Person] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _scan(photos: Path, out: Path, embedder: Embedder, s: Settings, progress: ProgressFn | None):
    index, stats = scan_folder(
        photos,
        embedder,
        cache_dir=s.cache_dir,
        max_side=s.max_side,
        exclude=[out],
        recursive=s.recursive,
        workers=s.workers,
        progress=progress,
    )
    return index.filter(min_score=s.min_score, min_size=s.min_face), stats


def _finish(
    index: FaceIndex,
    out: Path,
    groups: dict[str, list[str]],
    face_groups: dict[str, list[int]],
    s: Settings,
    title: str,
    scores: dict[tuple[str, str], float] | None = None,
) -> tuple[list[CopyOp], int, int]:
    ops = plan_copies(index.root, out, groups, scores)
    written, skipped = execute(ops, link=s.link, dry_run=s.dry_run)
    if not s.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        write_manifest(out / "manifest.csv", ops)
        previews = write_previews(out, index, face_groups, s.max_side) if s.previews else {}
        rows = [(g, len(p), previews.get(g)) for g, p in groups.items()]
        write_report(out, title, rows)
    return ops, written, skipped


def sort_by_people(
    photos: str | Path,
    out: str | Path,
    embedder: Embedder,
    threshold: float = 0.55,
    min_photos: int = 3,
    include_unknown: bool = True,
    include_no_faces: bool = True,
    settings: Settings | None = None,
    progress: ProgressFn | None = None,
) -> Result:
    """Copy every photo into a folder per person found (``person_001``...).

    People seen in fewer than ``min_photos`` photos are not given a folder.
    Photos where nobody was recognised go to ``_unknown``; photos without any
    face (landscapes, food) go to ``_no_faces``.
    """
    s = settings or Settings()
    photos, out = Path(photos).resolve(), Path(out).resolve()
    index, stats = _scan(photos, out, embedder, s, progress)

    people, labels = cluster_faces(
        index.embeddings, [f.photo for f in index.faces], threshold=threshold, min_photos=min_photos
    )
    groups: dict[str, list[str]] = {p.name: list(p.photos) for p in people}
    face_groups: dict[str, list[int]] = {p.name: list(p.face_ids) for p in people}

    assigned = {photo for p in people for photo in p.photos}
    with_faces = index.photos_with_faces()
    if include_unknown:
        unknown = sorted(with_faces - assigned)
        if unknown:
            groups[UNKNOWN] = unknown
    if include_no_faces:
        failed = set(index.errors)
        no_faces = sorted(set(index.photos) - with_faces - failed)
        if no_faces:
            groups[NO_FACES] = no_faces

    ops, written, skipped = _finish(index, out, groups, face_groups, s, "People found")
    warnings = [f"Could not read {rel}: {err}" for rel, err in index.errors.items()]
    return Result(stats, groups, ops, written, skipped, out, people, warnings)


def embed_references(
    embedder: Embedder, paths: Iterable[str | Path], max_side: int = 1600
) -> tuple[np.ndarray, list[str]]:
    """Embed the largest face in each reference photo."""
    vectors, warnings = [], []
    for p in paths:
        path = Path(p)
        try:
            faces = embedder.detect(load_image(path, max_side=max_side))
        except Exception as exc:
            warnings.append(f"Could not read reference {path.name}: {exc}")
            continue
        if not faces:
            warnings.append(f"No face found in reference {path.name}")
            continue
        if len(faces) > 1:
            warnings.append(
                f"{len(faces)} faces in reference {path.name}; using the largest one"
            )
        vectors.append(max(faces, key=lambda f: f.size).embedding)
    dim = vectors[0].shape[0] if vectors else 0
    matrix = np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, dim), np.float32)
    return matrix, warnings


def find_people(
    photos: str | Path,
    out: str | Path,
    embedder: Embedder,
    references: Mapping[str, Sequence[str | Path]],
    threshold: float = 0.4,
    settings: Settings | None = None,
    progress: ProgressFn | None = None,
) -> Result:
    """Copy the photos of each named person into ``out/<name>``.

    ``references`` maps a name to one or more photos of that person, e.g.
    ``{"sujwal": ["me1.jpg", "me2.jpg"], "priya": ["priya.png"]}``.
    """
    s = settings or Settings()
    photos, out = Path(photos).resolve(), Path(out).resolve()
    warnings: list[str] = []
    refs: dict[str, np.ndarray] = {}
    for name, paths in references.items():
        matrix, w = embed_references(embedder, paths, s.max_side)
        warnings.extend(w)
        if len(matrix) == 0:
            warnings.append(f"Skipping {name}: no usable reference face")
            continue
        refs[name] = matrix

    index, stats = _scan(photos, out, embedder, s, progress)
    groups: dict[str, list[str]] = {}
    face_groups: dict[str, list[int]] = {}
    scores: dict[tuple[str, str], float] = {}
    for name, matrix in refs.items():
        matches = match_reference(index.embeddings, matrix, threshold=threshold)
        photos_for_name: dict[str, float] = {}
        for m in matches:
            photo = index.faces[m.face_id].photo
            photos_for_name[photo] = max(photos_for_name.get(photo, -1.0), m.similarity)
        groups[name] = sorted(photos_for_name)
        face_groups[name] = [m.face_id for m in matches]
        scores.update({(name, p): sim for p, sim in photos_for_name.items()})

    ops, written, skipped = _finish(index, out, groups, face_groups, s, "Photos found", scores)
    warnings += [f"Could not read {rel}: {err}" for rel, err in index.errors.items()]
    return Result(stats, groups, ops, written, skipped, out, [], warnings)
