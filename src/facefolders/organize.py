"""Copy photos into per-person folders and write a manifest and previews.

Originals are never moved, renamed or modified.
"""

from __future__ import annotations

import csv
import filecmp
import html
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

from .images import load_image
from .index import FaceIndex


@dataclass
class CopyOp:
    src: Path
    dst: Path
    group: str
    photo: str  # relative path inside the photo folder
    score: float | None = None  # similarity for reference matches


def safe_group_name(name: str) -> str:
    """Refuse folder names that could escape the output folder (``..``, slashes, drive letters)."""
    if (
        not name
        or name in (".", "..")
        or any(c in name for c in '/\\:\0')
        or name.strip() != name
    ):
        raise ValueError(f"Unsafe folder name: {name!r}")
    return name


def plan_copies(
    root: Path,
    out: Path,
    assignments: dict[str, Sequence[str]],
    scores: dict[tuple[str, str], float] | None = None,
) -> list[CopyOp]:
    """Work out where each photo goes.

    A group photo appears in the folder of everyone in it. Photos keep their
    file name; if two photos from different subfolders share a name, later ones
    get ``_2``, ``_3``... so nothing is overwritten.
    """
    root = Path(root)
    out = Path(out)
    ops: list[CopyOp] = []
    for group, photos in assignments.items():
        safe_group_name(group)
        used: dict[str, str] = {}  # lower-cased dest name -> source rel path
        for rel in sorted(set(photos)):
            src = root / rel
            if ".." in Path(rel).parts or Path(rel).is_absolute():
                raise ValueError(f"Photo path escapes the photo folder: {rel!r}")
            name = src.name
            stem, suffix = src.stem, src.suffix
            n = 1
            while name.lower() in used and used[name.lower()] != rel:
                n += 1
                name = f"{stem}_{n}{suffix}"
            used[name.lower()] = rel
            ops.append(
                CopyOp(
                    src=src,
                    dst=out / group / name,
                    group=group,
                    photo=rel,
                    score=(scores or {}).get((group, rel)),
                )
            )
    return ops


def _same_file_content(a: Path, b: Path) -> bool:
    try:
        return a.stat().st_size == b.stat().st_size and filecmp.cmp(a, b, shallow=False)
    except OSError:
        return False


def _free_name(src: Path, dst: Path) -> Path | None:
    """Next ``name_copyN`` slot for ``src``, or None if an identical copy is already there."""
    n = 2
    while True:
        candidate = dst.with_name(f"{dst.stem}_copy{n}{dst.suffix}")
        if not candidate.exists():
            return candidate
        if _same_file_content(src, candidate):
            return None
        n += 1


def _try_hard_link(src: Path, dst: Path) -> bool:
    """Hard-link ``dst`` to ``src``; False when the OS or drive doesn't allow it."""
    try:
        os.link(src, dst)
    except OSError:
        return False
    return True


def execute(ops: Iterable[CopyOp], link: bool = False, dry_run: bool = False) -> tuple[int, int]:
    """Copy (or hard-link) files. Returns ``(written, skipped)``.

    Existing files are never deleted or overwritten. A destination that already
    holds an identical copy is skipped, so running the same command twice is
    safe and fast; if a different file already has that name, the photo is
    written next to it as ``name_copy2.jpg``.

    With ``link=True`` files are hard-linked when possible, which uses no extra
    disk space (falling back to copying across drives). Hard links share the
    data with the original, so editing the linked file also edits the original.
    """
    written = skipped = 0
    for op in ops:
        if op.dst.exists():
            free = None if _same_file_content(op.src, op.dst) else _free_name(op.src, op.dst)
            if free is None:
                skipped += 1
                continue
            op.dst = free
        if dry_run:
            written += 1
            continue
        op.dst.parent.mkdir(parents=True, exist_ok=True)
        if not (link and _try_hard_link(op.src, op.dst)):
            shutil.copy2(op.src, op.dst)
        written += 1
    return written, skipped


def write_manifest(path: Path, ops: Sequence[CopyOp]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "photo", "destination", "similarity"])
        for op in ops:
            w.writerow(
                [op.group, op.photo, op.dst.name, "" if op.score is None else f"{op.score:.3f}"]
            )


def face_crop(img: np.ndarray, bbox: Sequence[float], size: int = 112, margin: float = 0.25) -> Image.Image:
    """Square crop around a face box (BGR array in, RGB PIL image out)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = int(max(0, cx - side / 2))
    top = int(max(0, cy - side / 2))
    right = int(min(w, cx + side / 2))
    bottom = int(min(h, cy + side / 2))
    crop = img[top:bottom, left:right, ::-1]
    if crop.size == 0:
        crop = np.zeros((size, size, 3), np.uint8)
    return Image.fromarray(np.ascontiguousarray(crop)).resize((size, size), Image.Resampling.LANCZOS)


def write_previews(
    out: Path,
    index: FaceIndex,
    groups: dict[str, Sequence[int]],
    max_side: int,
    per_group: int = 8,
    tile: int = 112,
) -> dict[str, Path]:
    """Save a strip of face thumbnails per group in ``out/_previews``.

    The previews make it quick to see who ``person_003`` is before renaming the
    folder. Face boxes are in the coordinates of the downscaled image used for
    detection, so photos are reloaded at the same ``max_side``.
    """
    preview_dir = Path(out) / "_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    cache: dict[str, np.ndarray] = {}
    for group, face_ids in groups.items():
        best = sorted(face_ids, key=lambda i: -index.faces[i].score)
        chosen, seen_photos = [], set()
        for i in best:  # one face per photo for variety
            if index.faces[i].photo not in seen_photos:
                chosen.append(i)
                seen_photos.add(index.faces[i].photo)
            if len(chosen) >= per_group:
                break
        tiles = []
        for i in chosen:
            rec = index.faces[i]
            if rec.photo not in cache:
                if len(cache) > 32:
                    cache.clear()
                try:
                    cache[rec.photo] = load_image(index.root / rec.photo, max_side=max_side)
                except Exception:  # nosec B112
                    continue
            tiles.append(face_crop(cache[rec.photo], rec.bbox, size=tile))
        if not tiles:
            continue
        sheet = Image.new("RGB", (tile * len(tiles), tile), "white")
        for k, t in enumerate(tiles):
            sheet.paste(t, (k * tile, 0))
        dest = preview_dir / f"{group}.jpg"
        sheet.save(dest, quality=88)
        written[group] = dest
    return written


def write_report(out: Path, title: str, rows: Sequence[tuple[str, int, Path | None]]) -> Path:
    """A small static HTML page listing each group with its preview strip."""
    out = Path(out)
    items = []
    for group, count, preview in rows:
        img = (
            f'<img src="{html.escape(preview.relative_to(out).as_posix())}" alt="">'
            if preview
            else ""
        )
        items.append(
            f'<li><a href="{html.escape(group)}/">{html.escape(group)}</a>'
            f" <span>{count} photo{'s' if count != 1 else ''}</span><br>{img}</li>"
        )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#222}}
li{{list-style:none;margin:0 0 1.2rem}} a{{font-weight:600}} span{{color:#666}}
img{{margin-top:.3rem;border-radius:6px;max-width:100%}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p>Rename any folder to the person's name; the photos inside are copies.</p>
<ul>{''.join(items)}</ul>
</body></html>
"""
    path = out / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
