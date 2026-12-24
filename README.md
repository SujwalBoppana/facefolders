<h1 align="center">facefolders</h1>

<p align="center">
  <b>Sort photos into folders by face.</b><br>
  Group a folder of trip, wedding or event photos into one folder per person, or find every photo of someone from a reference picture.<br>
  Free, open source and offline. Your photos are copied, never moved or changed.
</p>

<p align="center">
  <a href="https://github.com/SujwalBoppana/facefolders/actions/workflows/ci.yml"><img src="https://github.com/SujwalBoppana/facefolders/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT licence">
  <img src="https://img.shields.io/badge/runs-offline-orange" alt="Runs offline">
</p>

<p align="center">
  <img src="docs/three-steps.svg" alt="Three steps: pick a folder, facefolders finds faces, you get a folder per person" width="900">
</p>

<p align="center">
  <img src="docs/before-after.svg" alt="Unsorted trip photos become one folder per person, plus a folder for photos without faces" width="900">
</p>

After a trip you have 1,500 photos and everyone wants "just the ones with me in them". `facefolders` finds the faces, works out who is who, and copies each person's photos into their own folder. A group photo lands in the folder of everyone in it.

```bash
pip install git+https://github.com/SujwalBoppana/facefolders.git

facefolders cluster ~/Pictures/Goa-Trip -o ~/Pictures/Goa-Trip-sorted   # everyone gets a folder
facefolders find    ~/Pictures/Goa-Trip -o ~/Pictures/Me -r me=selfie.jpg # just one person
```

## Demo videos

<table>
  <tr>
    <td align="center" width="50%">
      <a href="docs/videos/facefolders-showcase.mp4"><img src="docs/videos/facefolders-showcase.png" alt="Play the facefolders showcase video" width="100%"></a><br>
      <b>What it does</b> (1 min 16 s)
    </td>
    <td align="center" width="50%">
      <a href="docs/videos/facefolders-developer-setup.mp4"><img src="docs/videos/facefolders-developer-setup.png" alt="Play the developer setup video" width="100%"></a><br>
      <b>Developer setup</b> (2 min 47 s)
    </td>
  </tr>
</table>

Click a picture to play the video. The faces are cartoons. The terminal output in the developer video comes from real runs, and the test photos behind them aren't shown.

---

## Contents

- [Demo videos](#demo-videos)
- [Features](#features)
- [Install](#install)
- [Quick start](#quick-start)
  - [Mode 1: sort everyone (`cluster`)](#mode-1-sort-everyone-cluster)
  - [Mode 2: find specific people (`find`)](#mode-2-find-specific-people-find)
- [Web version](#web-version)
- [What you get](#what-you-get)
- [Command reference](#command-reference)
- [Tuning the results](#tuning-the-results)
- [Use it as a Python library](#use-it-as-a-python-library)
- [How it works](#how-it-works)
- [Speed](#speed)
- [Privacy and security](#privacy-and-security)
- [Hosting the web version](#hosting-the-web-version)
- [How it compares](#how-it-compares)
- [Development](#development)
- [Roadmap](#roadmap)
- [Licence and model terms](#licence-and-model-terms)

## Features

<p align="center"><img src="docs/features.svg" alt="Features: private, offline, accurate, fast re-runs, safe, group photos, web page, Python library" width="900"></p>

- **Two modes:** group everyone automatically, or pull out chosen people using one or more reference photos.
- **Accurate, modern model:** InsightFace face detection plus ArcFace 512-number face embeddings. These handle side angles, sunglasses and dim light far better than older dlib-based tools.
- **Private:** no uploads and no accounts. Everything runs locally on CPU, or on a GPU if you have one.
- **Safe:** copies only (or hard links with `--link`), `--dry-run` to preview, never overwrites, and never re-sorts its own output.
- **Fast re-runs:** faces are cached per photo, so trying a different threshold, or adding new photos, takes seconds. An interrupted scan resumes where it stopped.
- **Easy to check:** a `report.html` with face previews for each folder, plus a `manifest.csv` of every copy.
- **Handles real photo folders:** subfolders, EXIF rotation from phones, JPG, PNG, WebP, TIFF, and HEIC from iPhones (with an extra install).
- **Three ways to use it:** a `facefolders` command, a web page (`facefolders serve`), and a small Python API with a pluggable face model.

## Install

You need **Python 3.10 or newer** (3.11 to 3.13 is the smoothest).

```bash
# from GitHub (recommended for now)
pip install git+https://github.com/SujwalBoppana/facefolders.git

# with iPhone HEIC support
pip install "facefolders[heic] @ git+https://github.com/SujwalBoppana/facefolders.git"

# or from a clone, for development
git clone https://github.com/SujwalBoppana/facefolders.git
cd facefolders
pip install -e ".[dev,web]"
```

Using a virtual environment keeps things tidy:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install git+https://github.com/SujwalBoppana/facefolders.git
```

The **first run downloads the face model** (`buffalo_l`, about 280 MB) to `~/.insightface`. After that, everything works offline.

### Check your install

```bash
facefolders doctor
```

This prints your Python and package versions, and runs a quick face-detection self-test. If anything is wrong, it says so. Paste its output into an issue if you need help.

<details open>
<summary><b>Install problems?</b></summary>

- **`ImportError: libGL.so.1` or `libxcb.so.1`** (Linux servers, WSL, Docker): OpenCV's desktop build needs graphics libraries that headless systems don't have. Switch to the headless build:

  ```bash
  pip uninstall -y opencv-python && pip install opencv-python-headless
  ```

- **"Could not find a version that satisfies the requirement onnxruntime"**: your Python is too new or too old for the face model runtime. Use Python 3.11, 3.12 or 3.13.
- **Intel Mac:** recent `onnxruntime` releases only ship Apple Silicon builds. If the install fails, use Python 3.11 or 3.12, which can still pick up an older Intel build.
- **macOS (Apple Silicon):** works on CPU out of the box. For GPU, try `--gpu`, which uses CoreML when your `onnxruntime` build includes it.
- **NVIDIA GPU:** `pip uninstall onnxruntime && pip install onnxruntime-gpu`, then add `--gpu`.
- **The "Sort my photos" button stays grey in the web version:** update to 0.1.2 or newer (`pip install -U "facefolders[web] @ git+https://github.com/SujwalBoppana/facefolders.git"`). Older versions were blocked by the browser on many Windows PCs. The line under the button says what's still needed.
- **The first run seems stuck:** it's downloading the face model (about 280 MB) to `~/.insightface`. Later runs start straight away.
- **Someone is missing from the results:** people need to appear in at least 2 photos to get a folder (`--min-photos`). Everyone else is in `_unknown`.

</details>

## Quick start

### Mode 1: sort everyone (`cluster`)

```bash
facefolders cluster ~/Pictures/Goa-Trip -o ~/Pictures/Goa-Trip-sorted
```

<p align="center"><img src="docs/terminal-cluster.svg" alt="Terminal output of facefolders cluster: 120 photos scanned, 6 person folders and a no-faces folder" width="760"></p>

Then open `Goa-Trip-sorted/report.html` to see who each `person_00N` is, and rename the folders to people's names.

<p align="center"><img src="docs/report-preview.svg" alt="report.html lists each person folder with a strip of face thumbnails" width="720"></p>

### Mode 2: find specific people (`find`)

Give one or more photos of each person you want:

```bash
# one person, two reference photos
facefolders find ~/Pictures/Goa-Trip -o ~/Pictures/Me -r me=selfie.jpg -r me=passport.jpg

# the name can come from the file name: priya.jpg -> folder "priya"
facefolders find ~/Pictures/Goa-Trip -o ~/Pictures/Friends -r priya.jpg -r rahul.jpg

# or point at a folder of reference photos
facefolders find ~/Pictures/Goa-Trip -o ~/Pictures/Friends --refs ./faces
```

<p align="center"><img src="docs/terminal-find.svg" alt="Terminal output of facefolders find: 29 photos copied for one person" width="760"></p>

A `--refs` folder can look like either of these:

```text
faces/                      faces/
  priya.jpg                   priya/
  priya_2.jpg                   front.jpg
  rahul.png                     side.jpg
                              rahul/
                                selfie.png
```

**Tip:** each reference photo should show one face clearly. If it shows more than one, the largest is used. Two or three references (front, side, with sunglasses) work better than loosening the threshold.

### Try it first with `--dry-run`

```bash
facefolders cluster ~/Pictures/Goa-Trip -o ~/Pictures/Goa-Trip-sorted --dry-run
```

This prints how many photos would go where and writes nothing.

## Web version

Prefer clicking to typing commands? Start the web page:

```bash
pip install "facefolders[web] @ git+https://github.com/SujwalBoppana/facefolders.git"
facefolders serve            # then open http://localhost:8000
```

Pick a folder, choose **Everyone** or **Find people**, then name the people it finds and save. In Chrome and Edge, **Save to a folder** writes the folders straight to your disk. Other browsers get a **Download ZIP** button.

<p align="center"><img src="docs/web-privacy.svg" alt="Web version data flow: originals stay in the browser, smaller copies are analysed in server memory and dropped, face data is deleted after the session" width="900"></p>

The page is built so photos don't have to leave your device:

- **Your original photos stay in your browser.** It sends a smaller copy (1,600 px) of each photo, one at a time.
- **The server reads each copy in memory and drops it** once the faces are found. Images are never written to disk, and request bodies are never logged.
- **Only face positions and face fingerprints are kept**, in memory, for your session. They're deleted when you save your folders, press **Delete now** or close the tab, and automatically after 30 minutes without activity (`--ttl` changes this).
- **The folders are put together in your browser** from your originals, so no photos are sent back over the network.

Running `facefolders serve` on your own computer means nothing leaves it at all. To run it with Docker:

```bash
docker build -t facefolders .
docker run -p 8080:8080 facefolders     # open http://localhost:8080
```

## What you get

```text
Goa-Trip-sorted/
├── person_001/          ← every photo person 1 appears in (rename to "Priya")
├── person_002/
├── ...
├── _unknown/            ← photos whose faces were seen too rarely to group (strangers, blurry faces)
├── _no_faces/           ← landscapes, food, sunsets
├── _previews/           ← one strip of face thumbnails per folder
├── manifest.csv         ← group, original photo, copied file name, similarity
└── report.html          ← open this to see who is who
```

- People are numbered from the most photographed down.
- File names are kept. If two photos from different subfolders share a name, later ones get `_2`, `_3`, and so on.
- Running the same command again only copies what's new, and skips files already in place.

## Command reference

<details open>
<summary><b><code>facefolders cluster --help</code></b></summary>

```text
 Usage: facefolders cluster [OPTIONS] {photos}
 Find everyone in the photos and copy each person's photos to their own folder.
╭─ Arguments ──────────────────────────────────────────────────────────────────────────────────────╮
│ *    photos      <dir>  Folder of photos. [required]                                             │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ Options ────────────────────────────────────────────────────────────────────────────────────────╮
│ *  --out          -o      <dir>    Where to put the sorted copies. [required]                    │
│    --threshold    -t      <float>  Cosine distance for grouping. Lower = stricter (fewer         │
│                                    mix-ups, more splits).                                        │
│                                    [default: 0.55]                                               │
│    --min-photos           <int>    Only make a folder for people seen in at least this many      │
│                                    photos.                                                       │
│                                    [default: 2]                                                  │
│    --no-unknown           <bool>   Don't copy unrecognised photos to _unknown.                   │
│    --no-scenery           <bool>   Don't copy photos without faces to _no_faces.                 │
│    --model                <str>    InsightFace model pack: buffalo_l (accurate) or buffalo_s     │
│                                    (faster).                                                     │
│                                    [default: buffalo_l]                                          │
│    --gpu                  <bool>   Use CUDA / CoreML / DirectML if onnxruntime has it.           │
│    --max-side             <int>    Downscale photos to this many pixels on the long side before  │
│                                    detection.                                                    │
│                                    [default: 1600]                                               │
│    --min-score            <float>  Minimum face detection confidence (0-1). [default: 0.6]       │
│    --min-face             <float>  Ignore faces smaller than this many pixels (background        │
│                                    strangers).                                                   │
│                                    [default: 32.0]                                               │
│    --cache-dir            <dir>    Where to keep the face cache (default: user cache folder).    │
│    --workers              <int>    Photos processed at the same time. 0 = one per CPU core.      │
│                                    [default: 0]                                                  │
│    --link                 <bool>   Hard-link instead of copying (saves disk space; same drive    │
│                                    only).                                                        │
│    --dry-run              <bool>   Show what would happen without copying anything.              │
│    --no-previews          <bool>   Skip face preview images and report.html.                     │
│    --flat                 <bool>   Only look at the top folder, not subfolders.                  │
│    --help                 <bool>   Show this message and exit.                                   │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
```

</details>

<details>
<summary><b><code>facefolders find --help</code></b></summary>

```text
 Usage: facefolders find [OPTIONS] {photos}
 Copy the photos of specific people, given one or more reference photos of each.
╭─ Arguments ──────────────────────────────────────────────────────────────────────────────────────╮
│ *    photos      <dir>  Folder of photos. [required]                                             │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ Options ────────────────────────────────────────────────────────────────────────────────────────╮
│ *  --out          -o      <dir>        Where to put the sorted copies. [required]                │
│    --ref          -r      <list[str]>  Reference photo, as NAME=PATH or PATH (name taken from    │
│                                        file name). Repeatable.                                   │
│    --refs                 <dir>        Folder of reference photos: alice.jpg, alice_2.jpg, or    │
│                                        one subfolder per person.                                 │
│    --threshold    -t      <float>      Cosine similarity needed to count as a match. Higher =    │
│                                        stricter.                                                 │
│                                        [default: 0.4]                                            │
│    --model                <str>        InsightFace model pack: buffalo_l (accurate) or buffalo_s │
│                                        (faster).                                                 │
│                                        [default: buffalo_l]                                      │
│    --gpu                  <bool>       Use CUDA / CoreML / DirectML if onnxruntime has it.       │
│    --max-side             <int>        Downscale photos to this many pixels on the long side     │
│                                        before detection.                                         │
│                                        [default: 1600]                                           │
│    --min-score            <float>      Minimum face detection confidence (0-1). [default: 0.6]   │
│    --min-face             <float>      Ignore faces smaller than this many pixels (background    │
│                                        strangers).                                               │
│                                        [default: 32.0]                                           │
│    --cache-dir            <dir>        Where to keep the face cache (default: user cache         │
│                                        folder).                                                  │
│    --workers              <int>        Photos processed at the same time. 0 = one per CPU    │
│                                        core. [default: 0]                                        │
│    --link                 <bool>       Hard-link instead of copying (saves disk space; same      │
│                                        drive only).                                              │
│    --dry-run              <bool>       Show what would happen without copying anything.          │
│    --no-previews          <bool>       Skip face preview images and report.html.                 │
│    --flat                 <bool>       Only look at the top folder, not subfolders.              │
│    --help                 <bool>       Show this message and exit.                               │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
```

</details>

The face cache lives in `~/.cache/facefolders/` by default. Set `FACEFOLDERS_CACHE=/some/folder` or use `--cache-dir` to put it elsewhere. Delete it any time to start fresh.

## Tuning the results

| What you see | Try |
|---|---|
| Two different people in one folder | Lower the threshold: `cluster -t 0.5` |
| One person split across several folders | Raise the threshold: `cluster -t 0.6` |
| Lots of small folders of strangers | Raise `--min-photos` (for example `5`) or `--min-face` (for example `48`) |
| `find` misses photos of the person | Add more reference photos, or lower `find -t` to `0.35` |
| `find` picks up the wrong person | Raise `find -t` to `0.45` or `0.5` |
| Photos taken from far away are missed | Raise `--max-side` to `2400` (slower) and lower `--min-face` |

Because faces are cached, each retry only takes seconds. In `cluster`, `--threshold` is a **distance** (lower is stricter). In `find`, it is a **similarity** (higher is stricter).

## Use it as a Python library

```python
from facefolders import InsightFaceEmbedder, Settings, find_people, sort_by_people

model = InsightFaceEmbedder()                      # InsightFaceEmbedder(model="buffalo_s", gpu=True)

# Mode 1: everyone
result = sort_by_people("Goa-Trip", "Goa-Trip-sorted", model, threshold=0.55, min_photos=3)
for name, photos in result.groups.items():
    print(name, len(photos))

# Mode 2: chosen people, without copying anything yet
result = find_people(
    "Goa-Trip", "Friends", model,
    references={"priya": ["priya.jpg"], "rahul": ["rahul1.jpg", "rahul2.jpg"]},
    threshold=0.4,
    settings=Settings(dry_run=True),
)
print(result.groups["priya"][:5])
```

Lower-level pieces are available too:

```python
from facefolders import scan_folder, cluster_faces, match_reference

index, stats = scan_folder("Goa-Trip", model)     # cached faces + embeddings (N x 512)
people, labels = cluster_faces(index.embeddings, [f.photo for f in index.faces], threshold=0.55)
```

The face model sits behind a tiny `Embedder` protocol, a `detect(image) -> list[DetectedFace]` method, so you can plug in another model without touching the clustering or copying code. The test suite does exactly that with a fake model.

## How it works

<p align="center"><img src="docs/pipeline.svg" alt="Pipeline: photo folder, detect faces, embed, then cluster or find, then copy; with a face cache" width="900"></p>

1. **Find photos.** Walks the folder and its subfolders, skipping hidden folders and the output folder.
2. **Detect faces.** Each photo is turned upright using its EXIF rotation and downscaled to 1,600 px on the long side. InsightFace's SCRFD detector finds faces. Faces with low confidence, or smaller than `--min-face` pixels, are ignored.
3. **Embed.** Each face becomes an ArcFace embedding: 512 numbers, scaled so that the dot product of two faces is their cosine similarity. Photos of the same person score high and different people score low.
4. **Cache.** Results are saved per photo, keyed by file size and modification time, so only new or changed photos are processed next time.
5. **Group.**
   - `cluster` uses agglomerative clustering with average linkage on cosine distance. Average linkage merges two groups only when they are close *on average*, so one blurry face can't chain two people together, which is a common problem with DBSCAN. Groups seen in fewer than `--min-photos` photos go to `_unknown`.
   - `find` compares every face with each reference face and keeps the photos where some face passes the similarity threshold.
6. **Copy.** Files are copied (or hard-linked) into folders, then `manifest.csv`, face previews and `report.html` are written.

## Speed

Measured on a 4-core cloud CPU with no GPU, using 150 photos of 10 megapixels:

| Step | Time |
|---|---|
| First scan | about **0.25 s per photo**, so 1,500 photos take around 6 minutes |
| Web page, same 150 photos | about 35 s from pressing Sort to the results |
| Re-run from the cache (new threshold or mode) | a few seconds |
| One-time model download | about 280 MB |

Photos are processed in parallel, one per CPU core, with a single copy of the face model shared between them. More cores means faster scans. `--workers` sets the number by hand. A GPU (`--gpu`) or the smaller `--model buffalo_s` should be faster still.

## Privacy and security

- The command line and library run entirely on your computer. Photos are read and copied, never modified, moved or deleted.
- Face data is cached in `~/.cache/facefolders/` so re-runs are fast. Delete that folder to remove it, or point `FACEFOLDERS_CACHE` somewhere else.
- Output can never escape the output folder, existing files are never overwritten (a clash becomes `name_copy2.jpg`), and symlinked files are skipped.
- Very large images are refused, to block "decompression bomb" files.
- Every change is checked by tests, ruff, bandit and CodeQL, and Dependabot keeps dependencies current.

See [SECURITY.md](SECURITY.md) for the details and how to report a problem.

## Hosting the web version

You can host the web page for friends and family. Pick whichever fits:

| Option | Cost | Good for | Things to know |
|---|---|---|---|
| Your own computer (`facefolders serve`) | Free | Personal use | Nothing leaves your computer |
| Google Cloud Run | Pay per use. The monthly free tier includes 180,000 vCPU-seconds; after that, about $0.000024 per vCPU-second | Occasional use by friends | Scales to zero when idle. Run one instance (`--max-instances 1`), because sessions live in memory |
| Hugging Face Spaces (Docker) | Free CPU Basic (2 vCPU, 16 GB) is listed, but some new accounts report needing PRO ($9/month) | A public demo link | Slower on 2 vCPUs |
| Render | $25/month for 1 CPU and 2 GB | Always-on hosting | A fixed monthly bill |

Prices were checked on 23 December 2026 and change over time, so check the providers' pricing pages before deciding. A rough guide: one 1,500-photo session uses around 2,700 vCPU-seconds, so Cloud Run's free tier covers about 65 sessions a month. Whichever you choose, serve it over HTTPS, and remember that your host's own proxies and logs are outside facefolders' control. The InsightFace models are for non-commercial use, so keep a hosted copy free.

## How it compares

Several open-source projects group photos by face. Here's how `facefolders` differs:

| Project | What it is | How facefolders differs |
|---|---|---|
| Immich, PictoPy | Full photo gallery apps with face grouping | facefolders is a small tool for sorting a folder, not a gallery server or desktop app |
| LocalLens | Desktop GUI (dlib), Windows and macOS | Adds a CLI and Python API, a newer ArcFace model, and a reference-face mode |
| SortMoments | InsightFace clustering, GUI and CLI, mainly Windows | Adds reference-face mode, a face cache, pip install and cross-platform tests |
| face-grouper | CLI with dlib or ArcFace and DBSCAN | Uses average-linkage clustering, which avoids chaining, and adds face previews, a report and resumable scans |
| Sort-By-Face | FaceNet + Chinese Whispers (2021) | Maintained, deterministic results, and no Anaconda or manual model download |

## Development

```bash
git clone https://github.com/SujwalBoppana/facefolders.git
cd facefolders
pip install -e ".[dev,web]"

pytest                     # 44 tests; most use a fake face model and run in seconds
ruff check src tests scripts
bandit -q -r src scripts
python -m build            # builds the wheel and sdist
```

- Tests marked `model` use the real InsightFace model. They run automatically once `buffalo_l` is downloaded, or with `FACEFOLDERS_MODEL_TESTS=1`. Their photos are generated from InsightFace's bundled sample image, so no personal photos live in the repo.
- `scripts/evaluate.py` measures clustering quality on any labelled folder (one subfolder per person, such as the LFW dataset). It prints pairwise precision, recall and F1 for each threshold:

  ```bash
  python scripts/evaluate.py path/to/labelled --thresholds 0.45 0.5 0.55 0.6 0.65
  ```

Project layout:

```text
src/facefolders/
  cli.py        command line (Typer)
  sorter.py     high-level API: sort_by_people, find_people
  index.py      folder scan + per-photo face cache
  embedder.py   InsightFace backend behind the Embedder protocol
  cluster.py    clustering and reference matching
  organize.py   copying, manifest, previews, report.html
  images.py     finding and loading photos (EXIF, HEIC)
```

## Roadmap

- [ ] Local web page to review groups, merge or split them and name people before copying (FastAPI)
- [ ] Docker image for a home server or NAS
- [ ] Publish to PyPI (`pip install facefolders`); the release workflow is ready
- [ ] Faces from videos
- [ ] Filter by date and place from EXIF

Ideas and pull requests are welcome.

## FAQ

**Can it find all photos of me in a big folder?** Yes. Run `facefolders find <folder> -o <output> -r me=selfie.jpg`, or use **Find people** in the web page.

**Does it upload my photos?** The command line never does. The web page keeps your originals in the browser and sends only smaller copies, which are analysed in memory and discarded. See [Web version](#web-version).

**Does it work with iPhone HEIC photos?** Yes, with `pip install "facefolders[heic]"`. In the web page, HEIC works in browsers that can open it, such as Safari.

**Does it need a GPU?** No. It runs on any recent CPU. A GPU makes it faster.

**Is it like Google Photos face grouping?** It does the same kind of grouping, but on your own computer, and it gives you ordinary folders you can share.

## Licence and model terms

The code is released under the [MIT licence](LICENSE).

**Model terms:** the InsightFace pretrained models that facefolders downloads (`buffalo_l`, `buffalo_s`) are provided by the InsightFace project **for non-commercial research use only**. Personal use, such as sorting your own trip photos, fits that. For commercial use, get a licence from InsightFace or plug in a model you are allowed to use through the `Embedder` interface.

**Be considerate:** face recognition is personal. Sort photos of people who would be happy for you to do so, and don't use this tool to identify or track people.
