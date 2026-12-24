"""Finding and loading photos."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
}

# Refuse "decompression bombs": tiny files that expand to enormous images.
MAX_PIXELS = 120_000_000  # about a 120-megapixel photo
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

_heif_registered = False


def _register_heif() -> None:
    """Enable HEIC/HEIF (iPhone photos) when pillow-heif is installed."""
    global _heif_registered
    if _heif_registered:
        return
    _heif_registered = True
    try:
        from pillow_heif import register_heif_opener  # type: ignore

        register_heif_opener()
    except ImportError:
        pass


def find_images(
    root: Path,
    recursive: bool = True,
    exclude: Iterable[Path] = (),
) -> list[Path]:
    """Return every image under ``root``, sorted, skipping hidden folders.

    Folders listed in ``exclude`` (for example the output folder, when it sits
    inside the photo folder) are skipped so a second run never re-sorts its own
    copies.
    """
    root = Path(root).resolve()
    excluded = [Path(p).resolve() for p in exclude]
    found: list[Path] = []
    walker = os.walk(root) if recursive else [(str(root), [], os.listdir(root))]
    for dirpath, dirnames, filenames in walker:
        current = Path(dirpath)
        # Prune hidden and excluded folders in place so os.walk skips them.
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".")
            and not any(_is_relative_to((current / d).resolve(), ex) for ex in excluded)
        )
        for name in filenames:
            if name.startswith("."):
                continue
            path = current / name
            # Symlinked files are skipped so a link can't pull in files from elsewhere.
            if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file() and not path.is_symlink():
                found.append(path)
    return sorted(found)


def _is_relative_to(path: Path, other: Path) -> bool:
    try:
        path.relative_to(other)
        return True
    except ValueError:
        return False


def load_image(path: Path, max_side: int = 1600) -> np.ndarray:
    """Load a photo as a BGR uint8 array, upright and downscaled.

    Phone photos store rotation in EXIF, so the image is transposed first.
    Large photos are shrunk so the longest side is at most ``max_side`` pixels,
    which keeps detection fast without hurting accuracy on normal-sized faces.
    """
    _register_heif()
    with Image.open(path) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError(f"Image too large ({im.width}x{im.height})")
        if max_side and im.format == "JPEG":
            im.draft("RGB", (max_side, max_side))  # decode big JPEGs at reduced size: faster, less memory
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        if max_side and max(im.size) > max_side:
            # draft() already shrank it most of the way, so a bilinear step is enough (and faster)
            im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        rgb = np.asarray(im, dtype=np.uint8)
    return np.ascontiguousarray(rgb[:, :, ::-1])
