from __future__ import annotations

import io
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from facefolders.web import Limits, create_app  # noqa: E402

from .conftest import FakeEmbedder, make_photo  # noqa: E402


def png(tmp_path, people, seed):
    path = make_photo(tmp_path / f"{seed}.png", people, seed=seed)
    return path.read_bytes()


@pytest.fixture
def client():
    app = create_app(FakeEmbedder(), Limits(ttl_seconds=60, max_image_bytes=2_000_000))
    with TestClient(app) as c:
        c.app_ref = app
        yield c


def upload_trip(client, tmp_path, job):
    plan = [["red"], ["red", "green"], ["green"], ["green"], ["red"], [], ["blue"]]
    for i, people in enumerate(plan):
        r = client.put(f"/api/jobs/{job}/photos/p{i}", content=png(tmp_path, people, i),
                       headers={"Content-Type": "image/png"})
        assert r.status_code == 200, r.text
        assert len(r.json()["faces"]) == len(people)


def test_page_and_privacy_headers(client):
    r = client.get("/")
    assert r.status_code == 200 and "facefolders" in r.text
    assert r.headers["cache-control"] == "no-store"
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api/privacy").json()["stores_images"] is False


def test_cluster_flow_and_delete(client, tmp_path):
    job = client.post("/api/jobs").json()["job"]
    upload_trip(client, tmp_path, job)
    r = client.post(f"/api/jobs/{job}/cluster", json={"threshold": 0.55, "min_photos": 2, "min_face": 10})
    data = r.json()
    sizes = sorted(len(p["photos"]) for p in data["people"])
    assert sizes == [3, 3]  # red and green; blue seen once
    assert data["unknown"] == ["p6"] and data["no_faces"] == ["p5"]
    assert all("bbox" in f for p in data["people"] for f in p["faces"])

    assert client.post(f"/api/jobs/{job}/delete").json() == {"deleted": True}
    assert client.post(f"/api/jobs/{job}/cluster", json={}).status_code == 404


def test_find_flow(client, tmp_path):
    job = client.post("/api/jobs").json()["job"]
    upload_trip(client, tmp_path, job)
    ref = client.put(f"/api/jobs/{job}/references/Priya", content=png(tmp_path, ["green"], 50))
    assert ref.json()["ok"] is True
    none = client.put(f"/api/jobs/{job}/references/Nobody", content=png(tmp_path, [], 51))
    assert none.json()["ok"] is False
    data = client.post(f"/api/jobs/{job}/find", json={"threshold": 0.6, "min_face": 10}).json()
    assert data["people"][0]["id"] == "Priya"
    assert data["people"][0]["photos"] == ["p1", "p2", "p3"]


def test_sessions_expire(tmp_path):
    app = create_app(FakeEmbedder(), Limits(ttl_seconds=1))
    with TestClient(app) as c:
        job = c.post("/api/jobs").json()["job"]
        assert job in app.state.jobs
        time.sleep(1.2)
        app.state.sweep()  # the background sweeper may already have removed it
        assert job not in app.state.jobs
        assert c.post(f"/api/jobs/{job}/cluster", json={}).status_code == 404


def test_nothing_written_to_disk(client, tmp_path, monkeypatch):
    import builtins
    import tempfile

    data = png(tmp_path, ["red"], 3)
    job = client.post("/api/jobs").json()["job"]
    opened = []
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append((f, a)), real_open(f, *a, **k))[1])
    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    r = client.put(f"/api/jobs/{job}/photos/p0", content=data)
    assert r.status_code == 200
    writes = [f for f, a in opened if a and any(m in str(a[0]) for m in "wax")]
    assert writes == []


def test_limits(client, tmp_path):
    job = client.post("/api/jobs").json()["job"]
    big = io.BytesIO()
    Image.effect_noise((1500, 1500), 64).convert("RGB").save(big, "PNG")
    assert client.put(f"/api/jobs/{job}/photos/x", content=big.getvalue()).status_code == 413
    assert client.put(f"/api/jobs/{job}/photos/x", content=b"not an image").status_code == 415
    assert client.put(f"/api/jobs/{job}/photos/{'a' * 80}", content=png(tmp_path, [], 1)).status_code == 400
    assert client.put("/api/jobs/nope/photos/x", content=png(tmp_path, [], 1)).status_code == 404


def test_one_client_cannot_hold_every_session():
    app = create_app(FakeEmbedder(), Limits(max_jobs_per_client=2))
    with TestClient(app) as c:
        assert c.post("/api/jobs").status_code == 200
        assert c.post("/api/jobs").status_code == 200
        assert c.post("/api/jobs").status_code == 429


def test_bad_content_length_is_rejected(client):
    job = client.post("/api/jobs").json()["job"]
    r = client.put(f"/api/jobs/{job}/photos/p", content=b"x", headers={"Content-Length": "abc"})
    assert r.status_code in (400, 413)


def test_new_session_says_how_many_photos_to_send_at_once():
    app = create_app(FakeEmbedder(), Limits(ttl_seconds=60, concurrent_inference=5))
    with TestClient(app) as c:
        assert c.post("/api/jobs").json()["parallel"] == 5
    auto = create_app(FakeEmbedder(), Limits(ttl_seconds=60))
    with TestClient(auto) as c:
        assert c.post("/api/jobs").json()["parallel"] >= 1


def test_page_files_have_browser_safe_types(monkeypatch):
    # Many Windows PCs map .js to text/plain. With nosniff, the browser then
    # refuses to run the page's script and the Sort button never turns on.
    import mimetypes

    mimetypes.init()
    monkeypatch.setitem(mimetypes.types_map, ".js", "text/plain")
    monkeypatch.setitem(mimetypes.types_map, ".css", "text/plain")
    assert mimetypes.guess_type("app.js")[0] == "text/plain"
    app = create_app(FakeEmbedder(), Limits(ttl_seconds=60))
    with TestClient(app) as c:
        js = c.get("/static/app.js")
        css = c.get("/static/style.css")
        page = c.get("/")
    assert js.status_code == 200 and js.headers["content-type"].startswith("text/javascript")
    assert css.headers["content-type"].startswith("text/css")
    assert page.headers["content-type"].startswith("text/html")
    assert js.headers["x-content-type-options"] == "nosniff"


def test_page_explains_why_sort_is_off(client):
    page = client.get("/").text
    assert 'id="start-hint"' in page
    js = client.get("/static/app.js").text.replace("\r\n", "\n")  # Windows checkouts use CRLF
    assert "start-hint" in js and "pageshow" in js
    # a new result clears the last save message, and regroup is off once face data is deleted
    assert "finally {\n    if (!state.cancelled) updateStart();" in js  # Sort turns back on after a run
    assert '$("save-text").textContent = ""' in js and '$("regroup").disabled = true' in js
