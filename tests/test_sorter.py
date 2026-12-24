from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from facefolders import Settings, cluster_faces, find_people, match_reference, scan_folder, sort_by_people
from facefolders.images import find_images, load_image
from facefolders.organize import plan_copies

from .conftest import FakeEmbedder, make_photo


def settings(tmp_path: Path, **kw) -> Settings:
    return Settings(cache_dir=tmp_path / "cache", min_score=0.5, min_face=10, **kw)


def names(folder: Path) -> set[str]:
    return {p.name for p in folder.iterdir()} if folder.exists() else set()


def test_cluster_mode_groups_each_person(trip, tmp_path, embedder):
    out = tmp_path / "sorted"
    res = sort_by_people(trip, out, embedder, min_photos=3, settings=settings(tmp_path))

    people = [p for p in res.groups if not p.startswith("_")]
    assert len(people) == 4  # red, green, blue, yellow; the stranger is filtered out
    # Each person's folder holds every photo they appear in, and nothing else.
    sizes = sorted(len(res.groups[p]) for p in people)
    assert sizes == [3, 4, 5, 7]  # yellow 3, blue 4, green 5, red 7 (incl. duplicate name)
    assert res.groups["_no_faces"] == ["day2/IMG_0010.png", "day2/IMG_0011.png"]
    assert res.groups["_unknown"] == ["day2/IMG_0012.png"]

    biggest = out / people[0]
    assert len(list(biggest.iterdir())) == 7
    # Two different source files named IMG_0000.png must both survive.
    assert {"IMG_0000.png", "IMG_0000_2.png"} <= names(biggest)
    assert (out / "report.html").exists()
    assert (out / "_previews" / f"{people[0]}.jpg").exists()
    with open(out / "manifest.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(res.ops)


def test_originals_are_untouched(trip, tmp_path, embedder):
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in find_images(trip)}
    sort_by_people(trip, tmp_path / "out", embedder, settings=settings(tmp_path))
    after = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in find_images(trip)}
    assert before == after


def test_dry_run_writes_nothing(trip, tmp_path, embedder):
    out = tmp_path / "out"
    res = sort_by_people(trip, out, embedder, settings=settings(tmp_path, dry_run=True))
    assert res.written > 0
    assert not out.exists()


def test_cache_reuses_unchanged_photos(trip, tmp_path):
    s = settings(tmp_path)
    first = FakeEmbedder()
    _, stats1 = scan_folder(trip, first, cache_dir=s.cache_dir)
    assert first.calls == stats1.total == 17

    second = FakeEmbedder()
    _, stats2 = scan_folder(trip, second, cache_dir=s.cache_dir)
    assert second.calls == 0 and stats2.cached == 17

    # Change one photo and add one: only those two are processed again.
    make_photo(trip / "day1" / "IMG_0001.png", ["blue"], seed=123)
    make_photo(trip / "day3" / "new.png", ["green"], seed=5)
    os.utime(trip / "day1" / "IMG_0001.png", ns=(1, 1))
    third = FakeEmbedder()
    index, stats3 = scan_folder(trip, third, cache_dir=s.cache_dir)
    assert third.calls == 2 and stats3.cached == 16
    assert "day3/new.png" in index.photos


def test_cache_ignored_when_model_changes(trip, tmp_path):
    cache = tmp_path / "cache"
    scan_folder(trip, FakeEmbedder(), cache_dir=cache)
    other = FakeEmbedder()
    other.name = "fake:v2"
    scan_folder(trip, other, cache_dir=cache)
    assert other.calls == 17


def test_output_inside_photo_folder_is_not_rescanned(trip, tmp_path, embedder):
    out = trip / "sorted"
    s = settings(tmp_path)
    sort_by_people(trip, out, embedder, settings=s)
    res = sort_by_people(trip, out, FakeEmbedder(), settings=s)
    assert res.scan.total == 17
    assert res.written == 0 and res.skipped == len(res.ops)  # second run is a no-op


def test_find_mode_with_reference_photos(trip, tmp_path, embedder):
    ref_dir = tmp_path / "refs"
    red = make_photo(ref_dir / "red.png", ["red"], seed=500)
    blue = make_photo(ref_dir / "blue.png", ["blue"], seed=501)
    out = tmp_path / "found"
    res = find_people(
        trip, out, embedder, {"Red": [red], "Blue": [blue]}, threshold=0.6, settings=settings(tmp_path)
    )
    assert set(res.groups) == {"Red", "Blue"}
    assert len(res.groups["Red"]) == 7
    assert len(res.groups["Blue"]) == 4
    assert len(list((out / "Red").iterdir())) == 7
    assert not (out / "_unknown").exists()


def test_reference_without_face_warns(trip, tmp_path, embedder):
    empty = make_photo(tmp_path / "refs" / "empty.png", [], seed=1)
    res = find_people(trip, tmp_path / "out", embedder, {"Nobody": [empty]}, settings=settings(tmp_path))
    assert res.groups == {}
    assert any("No face found" in w for w in res.warnings)


def test_corrupt_file_is_reported_not_fatal(trip, tmp_path, embedder):
    (trip / "day1" / "broken.jpg").write_bytes(b"not an image")
    res = sort_by_people(trip, tmp_path / "out", embedder, settings=settings(tmp_path))
    assert res.scan.failed == 1
    assert any("broken.jpg" in w for w in res.warnings)
    assert "day1/broken.jpg" not in res.groups.get("_no_faces", [])


def test_tiny_faces_are_ignored(tmp_path, embedder):
    root = tmp_path / "photos"
    for i in range(3):
        make_photo(root / f"{i}.png", ["red"], size=12, seed=i)
    res = sort_by_people(root, tmp_path / "out", embedder, settings=settings(tmp_path).__class__(
        cache_dir=tmp_path / "c", min_face=32))
    assert [g for g in res.groups if not g.startswith("_")] == []


def test_cluster_faces_threshold_and_min_photos():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=32), rng.normal(size=32)
    emb = np.stack([a, a + 0.05, a - 0.05, b, b + 0.05]).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    photos = ["1", "2", "3", "4", "5"]
    people, labels = cluster_faces(emb, photos, threshold=0.3, min_photos=2)
    assert [len(p.face_ids) for p in people] == [3, 2]
    assert list(labels) == [0, 0, 0, 1, 1]
    people, labels = cluster_faces(emb, photos, threshold=0.3, min_photos=3)
    assert len(people) == 1 and list(labels[3:]) == [-1, -1]


def test_match_reference_picks_best_reference():
    e = np.eye(4, dtype=np.float32)
    matches = match_reference(e, e[[1, 2]], threshold=0.5)
    assert [m.face_id for m in matches] == [1, 2]
    assert match_reference(e[:0], e) == []


def test_plan_copies_handles_name_clashes(tmp_path):
    ops = plan_copies(tmp_path, tmp_path / "o", {"p": ["a/x.jpg", "b/x.jpg", "c/X.JPG"]})
    assert [o.dst.name for o in ops] == ["x.jpg", "x_2.jpg", "X_3.JPG"]


def test_load_image_applies_exif_rotation(tmp_path):
    from PIL import Image

    img = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees when displayed
    path = tmp_path / "rot.jpg"
    img.save(path, exif=exif)
    arr = load_image(path)
    assert arr.shape[:2] == (40, 20)


def test_load_image_downscales(tmp_path):
    from PIL import Image

    path = tmp_path / "big.png"
    Image.new("RGB", (4000, 3000)).save(path)
    assert load_image(path, max_side=800).shape[:2] == (600, 800)


def test_unsafe_group_names_are_refused(tmp_path):
    import pytest

    for bad in ["..", "../x", "a/b", "a\\b", "C:", "", " x"]:
        with pytest.raises(ValueError):
            plan_copies(tmp_path, tmp_path / "o", {bad: ["a.jpg"]})
    with pytest.raises(ValueError):
        plan_copies(tmp_path, tmp_path / "o", {"ok": ["../outside.jpg"]})


def test_existing_files_are_never_overwritten(tmp_path):
    from facefolders.organize import execute

    src = tmp_path / "src"
    make_photo(src / "a.png", ["red"], seed=1)
    out = tmp_path / "out"
    (out / "p").mkdir(parents=True)
    mine = out / "p" / "a.png"
    mine.write_bytes(b"my own file with the same name")
    ops = plan_copies(src, out, {"p": ["a.png"]})
    assert execute(ops) == (1, 0)
    assert mine.read_bytes() == b"my own file with the same name"
    assert (out / "p" / "a_copy2.png").read_bytes() == (src / "a.png").read_bytes()
    # A second run finds the identical copy and skips it.
    again = plan_copies(src, out, {"p": ["a.png"]})
    assert execute(again) == (0, 1)
    assert sorted(p.name for p in (out / "p").iterdir()) == ["a.png", "a_copy2.png"]


def test_symlinked_files_are_skipped(tmp_path):
    import sys

    import pytest

    if sys.platform == "win32":
        pytest.skip("creating symlinks needs admin rights on Windows")
    root = tmp_path / "photos"
    real = make_photo(tmp_path / "elsewhere" / "secret.png", ["red"])
    root.mkdir()
    (root / "link.png").symlink_to(real)
    make_photo(root / "ok.png", ["red"])
    assert [p.name for p in find_images(root)] == ["ok.png"]


def test_huge_images_are_refused(tmp_path, monkeypatch):
    import pytest
    from PIL import Image

    from facefolders import images

    path = tmp_path / "big.png"
    Image.new("RGB", (300, 300)).save(path)
    monkeypatch.setattr(images, "MAX_PIXELS", 1000)
    with pytest.raises(ValueError):
        load_image(path)


def test_model_loads_once_under_parallel_requests(monkeypatch):
    import threading
    import time

    from facefolders.embedder import InsightFaceEmbedder

    calls = []

    def slow_create(self):
        calls.append(1)
        time.sleep(0.2)
        return object()

    monkeypatch.setattr(InsightFaceEmbedder, "_create", slow_create)
    emb = InsightFaceEmbedder()
    threads = [threading.Thread(target=emb.load) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1


def test_import_errors_explain_the_real_cause():
    from facefolders.embedder import _import_help

    msg = _import_help(ImportError("libxcb.so.1: cannot open shared object file"))
    assert "opencv-python-headless" in msg
    assert "insightface" in _import_help(ImportError("No module named 'insightface'"))


class _SlowEmbedder(FakeEmbedder):
    """Records how many photos are being searched at the same moment."""

    def __init__(self, workers: int = 1) -> None:
        super().__init__()
        import threading

        self.workers = workers
        self._now = 0
        self.most_at_once = 0
        self._lock = threading.Lock()

    def detect(self, image):
        import time

        with self._lock:
            self._now += 1
            self.most_at_once = max(self.most_at_once, self._now)
        time.sleep(0.05)
        try:
            return super().detect(image)
        finally:
            with self._lock:
                self._now -= 1


def test_photos_are_processed_in_parallel_with_the_same_result(trip, tmp_path):
    serial = _SlowEmbedder(workers=1)
    a, _ = scan_folder(trip, serial, cache_dir=tmp_path / "c1")
    assert serial.most_at_once == 1
    parallel = _SlowEmbedder(workers=4)  # workers=0 (the default) follows the embedder
    b, stats = scan_folder(trip, parallel, cache_dir=tmp_path / "c2")
    assert parallel.most_at_once > 1
    assert stats.processed == len(a.photos)
    assert [(f.photo, f.bbox) for f in a.faces] == [(f.photo, f.bbox) for f in b.faces]
    assert np.allclose(a.embeddings, b.embeddings)


def test_parallel_model_runs_share_the_cpu_cores(monkeypatch):
    import insightface.app

    import facefolders.embedder as emb

    seen = {}

    class FakeFaceAnalysis:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def prepare(self, **kwargs):
            pass

    monkeypatch.setattr(insightface.app, "FaceAnalysis", FakeFaceAnalysis)
    monkeypatch.setattr(emb.os, "cpu_count", lambda: 8)
    emb.InsightFaceEmbedder(workers=4, providers=["CPUExecutionProvider"]).load()
    assert seen["sess_options"].intra_op_num_threads == 2
    seen.clear()
    emb.InsightFaceEmbedder(providers=["CPUExecutionProvider"]).load()  # one at a time: onnxruntime's own default
    assert "sess_options" not in seen
    assert emb.auto_workers() == 8 and emb.auto_workers(gpu=True) == 2
