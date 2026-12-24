from __future__ import annotations

from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from facefolders import cli

from .conftest import FakeEmbedder, make_photo

runner = CliRunner()


@pytest.fixture(autouse=True)
def fake_model(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "InsightFaceEmbedder", lambda **kw: FakeEmbedder())
    monkeypatch.setenv("FACEFOLDERS_CACHE", str(tmp_path / "cache"))


def test_cluster_command(trip, tmp_path):
    out = tmp_path / "out"
    r = runner.invoke(cli.app, ["cluster", str(trip), "-o", str(out), "--min-face", "10"])
    assert r.exit_code == 0, r.output
    assert "person_001" in r.output
    assert (out / "person_001").is_dir()


def test_find_command_with_refs_folder(trip, tmp_path):
    refs = tmp_path / "refs"
    make_photo(refs / "red.png", ["red"], seed=7)
    make_photo(refs / "red_2.png", ["red"], seed=8)
    make_photo(refs / "Blue" / "a.png", ["blue"], seed=9)
    out = tmp_path / "out"
    r = runner.invoke(
        cli.app, ["find", str(trip), "-o", str(out), "--refs", str(refs), "-t", "0.6", "--min-face", "10"]
    )
    assert r.exit_code == 0, r.output
    assert len(list((out / "red").iterdir())) == 7
    assert len(list((out / "Blue").iterdir())) == 4


def test_find_requires_a_reference(trip, tmp_path):
    r = runner.invoke(cli.app, ["find", str(trip), "-o", str(tmp_path / "o")])
    assert r.exit_code != 0


def test_dry_run_flag(trip, tmp_path):
    out = tmp_path / "out"
    r = runner.invoke(cli.app, ["cluster", str(trip), "-o", str(out), "--dry-run", "--min-face", "10"])
    assert r.exit_code == 0 and "Would copy" in r.output
    assert not out.exists()


def test_parse_references(tmp_path):
    a = make_photo(tmp_path / "priya_2.png", ["red"])
    b = make_photo(tmp_path / "x.png", ["red"])
    refs = cli.parse_references([str(a), f"Sujwal={b}"], None)
    assert refs == {"priya": [a], "Sujwal": [Path(str(b))]}
    with pytest.raises(typer.BadParameter):
        cli.parse_references(["../evil=" + str(b)], None)
    with pytest.raises(typer.BadParameter):
        cli.parse_references([str(tmp_path / "missing.jpg")], None)


def test_version():
    r = runner.invoke(cli.app, ["--version"])
    assert r.exit_code == 0 and "facefolders" in r.output


def test_cluster_default_keeps_people_seen_twice(tmp_path):
    root = tmp_path / "photos"
    for i in range(2):
        make_photo(root / f"r{i}.png", ["red"], seed=i)
    out = tmp_path / "out"
    r = runner.invoke(cli.app, ["cluster", str(root), "-o", str(out), "--min-face", "10"])
    assert r.exit_code == 0, r.output
    assert (out / "person_001").is_dir()  # someone in only 2 photos still gets a folder


def test_doctor_reports_and_fails_cleanly(monkeypatch):
    class Broken:
        def __init__(self, **kw):
            pass

        def detect(self, image):
            raise RuntimeError("model missing")

    monkeypatch.setattr(cli, "InsightFaceEmbedder", Broken)
    r = runner.invoke(cli.app, ["doctor"])
    assert "facefolders" in r.output and "Python" in r.output
    assert "self-test failed" in r.output
    assert r.exit_code == 1
