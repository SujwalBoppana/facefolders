# tripfaces

Sort a folder of trip photos into **one folder per person**, or pull out **every photo of someone** from a reference picture. It runs entirely on your own computer, and your photos are **copied, never moved or changed**.

```text
Trip/                         Trip-sorted/
  IMG_0001.jpg                  person_001/   ← everyone gets a folder (rename it to their name)
  IMG_0002.jpg      ──────▶     person_002/
  ...  (1,500 photos)           _unknown/     ← faces seen too rarely to group
                                _no_faces/    ← landscapes, food, sunsets
                                report.html   ← face previews so you know who is who
```

A group photo is copied into the folder of everyone in it.

## Why another face sorter?

There are a few projects in this space (Immich, PictoPy, LocalLens, SortMoments, face-grouper, Sort-By-Face). tripfaces aims to be the simplest one to drop into a workflow:

- **One `pip install`, a CLI and a Python API.** No desktop app, server or Anaconda setup.
- **Modern, accurate model:** InsightFace detection plus ArcFace embeddings (512-d), which handle side angles, sunglasses and dim light much better than dlib's older 128-d model.
- **Both modes:** cluster everyone (`cluster`), or find specific people from one or more reference photos (`find`).
- **Fast re-runs:** faces are cached per photo (keyed by size and modified time), so changing a threshold or adding photos takes seconds. Interrupted scans resume.
- **Safe by design:** copies only (or hard links with `--link`), `--dry-run`, never overwrites, and skips its own output folder.
- **Better grouping:** average-linkage clustering on cosine distance avoids the "chaining" of DBSCAN, where one blurry face can merge two people.
- **Private:** no uploads, no accounts. CPU by default, GPU if you have one.

## Install

Python 3.9 or newer.

```bash
pip install git+https://github.com/<you>/tripfaces   # or, from a clone:  pip install -e .
pip install "tripfaces[heic]"                         # optional: iPhone HEIC photos
```

The first run downloads the InsightFace `buffalo_l` model (about 280 MB) to `~/.insightface`.

> On Windows, `insightface` may need the "Desktop development with C++" build tools from Visual Studio to install.

## Use

### Sort everyone into folders

```bash
tripfaces cluster ~/Pictures/Goa-Trip -o ~/Pictures/Goa-Trip-sorted
```

Open `report.html` in the output folder to see a strip of faces for each `person_00N`, then rename the folders to people's names.

### Find one person (or a few) from reference photos

```bash
# one person, one or more reference photos
tripfaces find ~/Pictures/Goa-Trip -o ~/Pictures/Me -r me=selfie.jpg -r me=passport.jpg

# several people: a folder with alice.jpg, alice_2.jpg, bob.png, or one subfolder per person
tripfaces find ~/Pictures/Goa-Trip -o ~/Pictures/Friends --refs ./faces
```

Each person gets `out/<name>/`. Two or three reference photos (front, side, with sunglasses) help more than loosening the threshold.

### Useful options

| Option | Default | What it does |
|---|---|---|
| `-t, --threshold` | `0.55` (cluster) / `0.4` (find) | Cluster: cosine distance to merge; lower is stricter. Find: similarity needed; higher is stricter. |
| `--min-photos` | `3` | Cluster only: people in fewer photos go to `_unknown`. |
| `--min-face` | `32` | Ignore faces smaller than this many pixels, such as strangers far in the background. |
| `--dry-run` | off | Show what would be copied, write nothing. |
| `--link` | off | Hard-link instead of copying: no extra disk space (same drive only). |
| `--gpu` | off | Use CUDA, CoreML or DirectML if your `onnxruntime` build has it. |
| `--model` | `buffalo_l` | `buffalo_s` is faster and smaller, slightly less accurate. |
| `--no-unknown`, `--no-scenery` | off | Skip the `_unknown` or `_no_faces` folders. |

Run `tripfaces cluster --help` or `tripfaces find --help` for everything.

**Tuning:** if two people share a folder, lower `--threshold` (for example to `0.5`). If one person is split over several folders, raise it (for example to `0.6`). Thanks to the cache, each retry only takes seconds.

### Python API

```python
from tripfaces import InsightFaceEmbedder, Settings, find_people, sort_by_people

model = InsightFaceEmbedder()                       # or InsightFaceEmbedder(model="buffalo_s", gpu=True)
result = sort_by_people("Goa-Trip", "Goa-Trip-sorted", model, threshold=0.55)
print({name: len(photos) for name, photos in result.groups.items()})

find_people("Goa-Trip", "Me", model, {"me": ["selfie.jpg"]}, settings=Settings(dry_run=True))
```

The face model sits behind a small `Embedder` protocol (`detect(image) -> [DetectedFace]`), so another backend can be swapped in.

## How it works

1. **Scan:** every image is opened upright (EXIF rotation applied) and downscaled to 1600 px. InsightFace finds faces and turns each one into a 512-number ArcFace embedding. Results are cached in `~/.cache/tripfaces/` (set `TRIPFACES_CACHE` to change it).
2. **Filter:** faces with low detector confidence or that are very small are dropped.
3. **Group:**
   - `cluster` runs agglomerative clustering (average linkage, cosine distance) and keeps groups seen in at least `--min-photos` photos.
   - `find` compares every face with the reference faces and keeps those above the similarity threshold.
4. **Copy:** photos are copied into folders, file names are kept (clashes get `_2`, `_3`), and `manifest.csv`, previews and `report.html` are written. Re-running skips files that are already there.

## Speed

On a 4-core cloud CPU with no GPU, a scan takes about **0.45 s per 6-megapixel photo**, so 1,500 photos take around 11 minutes the first time. Re-running from the cache takes seconds. A GPU, or `--model buffalo_s`, should be noticeably faster.

## Measuring accuracy

`scripts/evaluate.py` scores clustering on any labelled folder (one subfolder per person, for example the LFW dataset) and prints pairwise precision, recall and F1 for several thresholds:

```bash
python scripts/evaluate.py path/to/lfw --thresholds 0.45 0.5 0.55 0.6 0.65
```

## Development

```bash
pip install -e ".[dev]"
pytest            # fast tests use a fake face model; real-model tests run once buffalo_l is downloaded
ruff check src tests
```

## Roadmap

- Local web page to review clusters, merge or split them and name people before copying (FastAPI)
- Docker image for running it on a home server or NAS
- Video frames, and time and place filters from EXIF
- Publish to PyPI

## Licence

The code is MIT licensed. **The InsightFace pretrained models (`buffalo_l`, `buffalo_s`) are released by InsightFace for non-commercial research use only**, so check their terms before using this commercially, or plug in a model you're licensed to use.
