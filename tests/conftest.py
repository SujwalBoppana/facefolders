"""Test helpers.

Real face models are big and slow, so most tests use ``FakeEmbedder``: each
"person" is a solid coloured square drawn on a grey photo. The fake detector
finds the squares, and maps each colour to a fixed random identity vector plus a
little noise, which behaves like real face embeddings for clustering.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from facefolders.embedder import DetectedFace, normalise

BACKGROUND = (128, 128, 128)

PEOPLE = {
    "red": (220, 30, 30),
    "green": (30, 200, 30),
    "blue": (30, 30, 220),
    "yellow": (230, 220, 20),
    "stranger": (120, 20, 160),
}


def _identity(color_bgr: tuple[int, int, int], dim: int = 64) -> np.ndarray:
    seed = int(hashlib.sha1(bytes(color_bgr)).hexdigest()[:8], 16)
    return normalise(np.random.default_rng(seed).normal(size=dim))


class FakeEmbedder:
    name = "fake:v1"

    def __init__(self, noise: float = 0.15) -> None:
        self.noise = noise
        self.calls = 0

    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        self.calls += 1
        h, w = image.shape[:2]
        flat = image.reshape(-1, 3)
        colors = {tuple(int(v) for v in c) for c in np.unique(flat, axis=0)}
        bg = tuple(reversed(BACKGROUND))
        faces = []
        for color in sorted(colors - {bg}):
            mask = np.all(image == np.array(color, dtype=np.uint8), axis=2)
            ys, xs = np.nonzero(mask)
            if len(xs) < 16:
                continue
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            rng = np.random.default_rng(int(x1) * 7919 + int(y1) * 104729 + w + h)
            emb = normalise(_identity(color) + self.noise * rng.normal(size=64) / 8)
            faces.append(DetectedFace(bbox=(float(x1), float(y1), float(x2), float(y2)), score=0.99, embedding=emb))
        return faces


def make_photo(path: Path, people: list[str], size: int = 60, seed: int = 0) -> Path:
    """Draw one square per person at a position that varies with ``seed``."""
    img = Image.new("RGB", (400, 300), BACKGROUND)
    rng = np.random.default_rng(seed)
    for k, person in enumerate(people):
        x = 20 + k * 120 + int(rng.integers(0, 30))
        y = 40 + int(rng.integers(0, 150))
        img.paste(PEOPLE[person], (x, y, x + size, y + size))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def trip(tmp_path: Path) -> Path:
    """A small 'trip': solo shots, group shots, scenery and a background stranger."""
    root = tmp_path / "trip"
    plan = [
        ["red"], ["red"], ["red", "green"], ["green"], ["green", "blue"],
        ["blue"], ["blue"], ["red", "green", "blue"], ["red"], ["green"],
        [], [],                     # landscapes
        ["stranger"],               # someone seen once
        ["yellow"], ["yellow"], ["yellow", "red"],
    ]
    for i, people in enumerate(plan):
        sub = "day1" if i < 8 else "day2"
        make_photo(root / sub / f"IMG_{i:04d}.png", people, seed=i)
    # Same file name in two folders, to check collision handling.
    make_photo(root / "day2" / "IMG_0000.png", ["red"], seed=99)
    return root
