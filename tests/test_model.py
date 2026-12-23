"""End-to-end tests with the real InsightFace model.

They run when the model is already downloaded (``~/.insightface/models``) or
when ``FACEFOLDERS_MODEL_TESTS=1`` is set, and are skipped otherwise.

The photos are built from InsightFace's own sample image ``t1.jpg`` (six
people): each face is cut out with different framing, mirrored, brightened or
darkened, and pasted into solo and group shots.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageOps

insightface = pytest.importorskip("insightface")

MODEL_DIR = Path.home() / ".insightface" / "models" / "buffalo_l"
if not (MODEL_DIR.exists() or os.environ.get("FACEFOLDERS_MODEL_TESTS") == "1"):
    pytest.skip("InsightFace model not downloaded", allow_module_level=True)

pytestmark = pytest.mark.model

from facefolders import InsightFaceEmbedder, Settings, find_people, sort_by_people  # noqa: E402


@pytest.fixture(scope="module")
def embedder():
    return InsightFaceEmbedder()


def _sample_people(embedder) -> list[Image.Image]:
    from insightface.data import get_image

    bgr = get_image("t1")
    faces = sorted(embedder.detect(bgr), key=lambda f: f.bbox[0])
    rgb = Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))
    crops = []
    for f in faces:
        x1, y1, x2, y2 = f.bbox
        w, h = x2 - x1, y2 - y1
        crops.append(rgb.crop((int(x1 - w * 0.6), int(y1 - h * 0.6), int(x2 + w * 0.6), int(y2 + h * 0.8))))
    return crops


def _variant(img: Image.Image, k: int) -> Image.Image:
    if k % 2:
        img = ImageOps.mirror(img)
    img = ImageEnhance.Brightness(img).enhance([1.0, 0.7, 1.25][k % 3])
    scale = [1.6, 1.2, 2.0][k % 3]
    return img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)


@pytest.fixture(scope="module")
def real_trip(tmp_path_factory, embedder):
    root = tmp_path_factory.mktemp("real") / "trip"
    root.mkdir()
    people = _sample_people(embedder)
    assert len(people) == 6
    n = 0
    # Three solo shots of each person.
    for pid, face in enumerate(people):
        for k in range(3):
            v = _variant(face, k + pid)
            canvas = Image.new("RGB", (v.width + 200, v.height + 120), (90, 140, 200))
            canvas.paste(v, (100, 60))
            canvas.save(root / f"solo_{pid}_{k}.jpg", quality=90)
            n += 1
    # Group shots of neighbours: (0,1), (2,3), (4,5).
    for a in (0, 2, 4):
        left, right = _variant(people[a], 3), _variant(people[a + 1], 4)
        canvas = Image.new("RGB", (left.width + right.width + 120, max(left.height, right.height) + 80), (60, 120, 60))
        canvas.paste(left, (40, 40))
        canvas.paste(right, (80 + left.width, 40))
        canvas.save(root / f"group_{a}.jpg", quality=90)
    Image.new("RGB", (800, 600), (30, 90, 160)).save(root / "sky.jpg")
    return root, people


def test_real_cluster_finds_six_people(real_trip, tmp_path, embedder):
    root, _ = real_trip
    s = Settings(cache_dir=tmp_path / "cache", min_face=20)
    res = sort_by_people(root, tmp_path / "out", embedder, min_photos=3, settings=s)
    people = {g: p for g, p in res.groups.items() if not g.startswith("_")}
    assert len(people) == 6
    for photos in people.values():
        solos = {p.split("_")[1] for p in photos if p.startswith("solo_")}
        assert len(solos) == 1  # no mixing of two people
        assert len(photos) == 4  # 3 solo + 1 group shot
    assert res.groups["_no_faces"] == ["sky.jpg"]


def test_real_find_by_reference(real_trip, tmp_path, embedder):
    root, people = real_trip
    ref = tmp_path / "me.jpg"
    _variant(people[2], 5).save(ref)
    s = Settings(cache_dir=tmp_path / "cache", min_face=20)
    res = find_people(root, tmp_path / "out", embedder, {"me": [ref]}, settings=s)
    assert sorted(res.groups["me"]) == ["group_2.jpg", "solo_2_0.jpg", "solo_2_1.jpg", "solo_2_2.jpg"]
