"""Command line interface: ``facefolders cluster`` and ``facefolders find``."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table

from . import __version__
from .embedder import InsightFaceEmbedder, auto_workers
from .images import IMAGE_EXTENSIONS
from .sorter import NO_FACES, UNKNOWN, Result, Settings, find_people, sort_by_people

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Sort trip photos into folders by the people in them. Runs locally; photos are copied, never moved.",
)
console = Console()

_SAFE = re.compile(r"[^\w\- .]+", re.UNICODE)


def _version(value: bool) -> None:
    if value:
        console.print(f"facefolders {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", callback=_version, is_eager=True, help="Show version."),
) -> None:
    pass


def _common_settings(max_side, min_score, min_face, cache_dir, workers, link, dry_run, no_previews, flat) -> Settings:
    return Settings(
        max_side=max_side,
        min_score=min_score,
        min_face=min_face,
        cache_dir=cache_dir,
        workers=workers,
        recursive=not flat,
        link=link,
        dry_run=dry_run,
        previews=not no_previews,
    )


def _run_with_progress(fn):
    started = time.time()
    with Progress(
        TextColumn("[bold]Scanning faces"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
    ) as bar:
        task = bar.add_task("scan", total=None)

        def progress(done: int, total: int, _photo: str) -> None:
            bar.update(task, completed=done, total=total)

        result = fn(progress)
    return result, time.time() - started


def _print_result(result: Result, seconds: float, dry_run: bool) -> None:
    s = result.scan
    console.print(
        f"Scanned [bold]{s.total}[/] photos in {seconds:.0f}s "
        f"({s.processed} new, {s.cached} from cache, {s.failed} unreadable), "
        f"{s.faces} faces."
    )
    table = Table(show_header=True, header_style="bold")
    table.add_column("Folder")
    table.add_column("Photos", justify="right")
    for group, photos in result.groups.items():
        table.add_row(group, str(len(photos)))
    if result.groups:
        console.print(table)
    verb = "Would copy" if dry_run else "Copied"
    console.print(f"{verb} {result.written} files, {result.skipped} already there.")
    if not dry_run and result.groups:
        console.print(f"Output: {result.out}  (open report.html to see who is who)")
    for w in result.warnings[:20]:
        console.print(f"[yellow]Warning:[/] {w}")
    if len(result.warnings) > 20:
        console.print(f"[yellow]...and {len(result.warnings) - 20} more warnings[/]")


# Shared options -----------------------------------------------------------------

PhotosArg = typer.Argument(..., exists=True, file_okay=False, resolve_path=True, help="Folder of photos.")
OutOpt = typer.Option(..., "--out", "-o", file_okay=False, resolve_path=True, help="Where to put the sorted copies.")
ModelOpt = typer.Option("buffalo_l", help="InsightFace model pack: buffalo_l (accurate) or buffalo_s (faster).")
GpuOpt = typer.Option(False, "--gpu", help="Use CUDA / CoreML / DirectML if onnxruntime has it.")
MaxSideOpt = typer.Option(1600, help="Downscale photos to this many pixels on the long side before detection.")
MinScoreOpt = typer.Option(0.6, help="Minimum face detection confidence (0-1).")
MinFaceOpt = typer.Option(32.0, help="Ignore faces smaller than this many pixels (background strangers).")
CacheOpt = typer.Option(None, file_okay=False, help="Where to keep the face cache (default: user cache folder).")
WorkersOpt = typer.Option(0, help="Photos processed at the same time. 0 = one per CPU core.")
LinkOpt = typer.Option(
    False, "--link", help="Hard-link instead of copying: no extra space, same drive only. Edits affect the original."
)
DryOpt = typer.Option(False, "--dry-run", help="Show what would happen without copying anything.")
NoPrevOpt = typer.Option(False, "--no-previews", help="Skip face preview images and report.html.")
FlatOpt = typer.Option(False, "--flat", help="Only look at the top folder, not subfolders.")


@app.command()
def cluster(
    photos: Path = PhotosArg,
    out: Path = OutOpt,
    threshold: float = typer.Option(
        0.55, "--threshold", "-t", help="Cosine distance for grouping. Lower = stricter (fewer mix-ups, more splits)."
    ),
    min_photos: int = typer.Option(2, help="Only make a folder for people seen in at least this many photos."),
    no_unknown: bool = typer.Option(False, "--no-unknown", help=f"Don't copy unrecognised photos to {UNKNOWN}."),
    no_scenery: bool = typer.Option(False, "--no-scenery", help=f"Don't copy photos without faces to {NO_FACES}."),
    model: str = ModelOpt,
    gpu: bool = GpuOpt,
    max_side: int = MaxSideOpt,
    min_score: float = MinScoreOpt,
    min_face: float = MinFaceOpt,
    cache_dir: Optional[Path] = CacheOpt,
    workers: int = WorkersOpt,
    link: bool = LinkOpt,
    dry_run: bool = DryOpt,
    no_previews: bool = NoPrevOpt,
    flat: bool = FlatOpt,
) -> None:
    """Find everyone in the photos and copy each person's photos to their own folder."""
    workers = workers or auto_workers(gpu)
    settings = _common_settings(max_side, min_score, min_face, cache_dir, workers, link, dry_run, no_previews, flat)
    embedder = InsightFaceEmbedder(model=model, gpu=gpu, workers=workers)
    result, secs = _run_with_progress(
        lambda progress: sort_by_people(
            photos,
            out,
            embedder,
            threshold=threshold,
            min_photos=min_photos,
            include_unknown=not no_unknown,
            include_no_faces=not no_scenery,
            settings=settings,
            progress=progress,
        )
    )
    _print_result(result, secs, dry_run)


def _name_from_stem(stem: str) -> str:
    """'priya_2' -> 'priya', 'Sujwal-front' stays as is."""
    return re.sub(r"[_\-]\d+$", "", stem)


def _safe_name(name: str) -> str:
    cleaned = _SAFE.sub("_", name).strip(" .")
    if not cleaned or cleaned.startswith("_"):
        raise typer.BadParameter(f"'{name}' is not a usable folder name")
    return cleaned


def parse_references(refs: List[str], refs_dir: Optional[Path]) -> dict[str, list[Path]]:
    """Turn ``--ref name=photo.jpg`` / ``--ref photo.jpg`` / ``--refs DIR`` into a mapping."""
    people: dict[str, list[Path]] = {}

    def add(name: str, path: Path) -> None:
        if not path.is_file():
            raise typer.BadParameter(f"Reference photo not found: {path}")
        people.setdefault(_safe_name(name), []).append(path)

    for item in refs:
        if "=" in item and not Path(item).exists():
            name, _, path = item.partition("=")
            add(name.strip(), Path(path.strip()).expanduser())
        else:
            p = Path(item).expanduser()
            add(_name_from_stem(p.stem), p)

    if refs_dir:
        for entry in sorted(refs_dir.iterdir()):
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                for f in sorted(entry.iterdir()):
                    if f.suffix.lower() in IMAGE_EXTENSIONS:
                        add(entry.name, f)
            elif entry.suffix.lower() in IMAGE_EXTENSIONS:
                add(_name_from_stem(entry.stem), entry)
    return people


@app.command()
def find(
    photos: Path = PhotosArg,
    out: Path = OutOpt,
    ref: List[str] = typer.Option(
        [], "--ref", "-r", help="Reference photo, as NAME=PATH or PATH (name taken from file name). Repeatable."
    ),
    refs_dir: Optional[Path] = typer.Option(
        None,
        "--refs",
        exists=True,
        file_okay=False,
        help="Folder of reference photos: alice.jpg, alice_2.jpg, or one subfolder per person.",
    ),
    threshold: float = typer.Option(
        0.4, "--threshold", "-t", help="Cosine similarity needed to count as a match. Higher = stricter."
    ),
    model: str = ModelOpt,
    gpu: bool = GpuOpt,
    max_side: int = MaxSideOpt,
    min_score: float = MinScoreOpt,
    min_face: float = MinFaceOpt,
    cache_dir: Optional[Path] = CacheOpt,
    workers: int = WorkersOpt,
    link: bool = LinkOpt,
    dry_run: bool = DryOpt,
    no_previews: bool = NoPrevOpt,
    flat: bool = FlatOpt,
) -> None:
    """Copy the photos of specific people, given one or more reference photos of each."""
    references = parse_references(ref, refs_dir)
    if not references:
        raise typer.BadParameter("Give at least one --ref or --refs folder.")
    workers = workers or auto_workers(gpu)
    settings = _common_settings(max_side, min_score, min_face, cache_dir, workers, link, dry_run, no_previews, flat)
    embedder = InsightFaceEmbedder(model=model, gpu=gpu, workers=workers)
    result, secs = _run_with_progress(
        lambda progress: find_people(
            photos, out, embedder, references, threshold=threshold, settings=settings, progress=progress
        )
    )
    _print_result(result, secs, dry_run)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Address to listen on. Use 0.0.0.0 inside Docker or on a server."),
    port: int = typer.Option(8000, help="Port to listen on."),
    ttl: int = typer.Option(30, help="Minutes before an idle session's face data is deleted."),
    model: str = ModelOpt,
    gpu: bool = GpuOpt,
) -> None:
    """Start the web version: a page where you pick photos and save sorted folders.

    On your own computer nothing leaves it. On a server, the browser uploads only
    downscaled copies, which are analysed in memory and never saved.
    """
    try:
        import uvicorn

        from .web import Limits, create_app
    except ImportError:
        console.print('The web version needs extra packages: pip install "facefolders[web]"')
        raise typer.Exit(1) from None
    workers = auto_workers(gpu)
    embedder = InsightFaceEmbedder(model=model, gpu=gpu, workers=workers)
    console.print("Loading the face model (the first run downloads about 280 MB)...")
    embedder.load()
    web_app = create_app(embedder, Limits(ttl_seconds=ttl * 60, concurrent_inference=workers))
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host  # nosec B104
    console.print(f"facefolders web is running at http://{shown}:{port}")
    # access_log=False: request paths would only hold random ids, but keep logs quiet anyway.
    uvicorn.run(web_app, host=host, port=port, access_log=False, log_level="warning")


@app.command()
def doctor(
    model: str = ModelOpt,
    gpu: bool = GpuOpt,
) -> None:
    """Check that facefolders is installed correctly and can find faces. Paste the output into a bug report."""
    import platform
    from importlib import metadata

    ok = True
    console.print(f"facefolders {__version__}")
    console.print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    for pkg in ("numpy", "pillow", "scikit-learn", "onnxruntime", "insightface", "opencv-python",
                "opencv-python-headless", "pillow-heif", "fastapi", "uvicorn"):
        try:
            console.print(f"  {pkg} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            console.print(f"  {pkg} (not installed)")
    try:
        import onnxruntime as ort

        console.print(f"onnxruntime providers: {', '.join(ort.get_available_providers())}")
    except Exception as exc:  # pragma: no cover - depends on the install
        ok = False
        console.print(f"[red]onnxruntime failed to load:[/] {exc}")
    try:
        import cv2

        console.print(f"OpenCV {cv2.__version__}")
    except Exception as exc:  # pragma: no cover - depends on the install
        ok = False
        console.print(f"[red]OpenCV failed to load:[/] {exc}")
    try:
        from insightface.data import get_image

        embedder = InsightFaceEmbedder(model=model, gpu=gpu)
        console.print("Loading the face model (the first run downloads about 280 MB)...")
        faces = embedder.detect(get_image("t1"))
        console.print(f"Self-test on InsightFace's sample photo: found {len(faces)} faces (expected 6).")
        ok = ok and len(faces) >= 5
    except Exception as exc:
        ok = False
        console.print(f"[red]Face model self-test failed:[/] {type(exc).__name__}: {exc}")
    if ok:
        console.print("[green]Everything looks good.[/]")
    else:
        console.print("[red]Something is wrong.[/] Please open an issue and paste this output.")
        raise typer.Exit(1)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
