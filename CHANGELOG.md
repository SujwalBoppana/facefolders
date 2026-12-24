# Changelog

## 0.1.3 (2026-12-24)

- Faster: photos are now processed in parallel, one per CPU core, sharing a single copy of the face model. Every face in a photo is matched in one model run instead of one run per face, and big photos are shrunk with a quicker resize. On a 4-core computer, 150 photos went from 77 s to 43 s on the command line, and from 66 s to 34 s on the web page. Groups and face fingerprints are the same as before.
- `--workers` now means photos processed at the same time, and defaults to one per CPU core.
- The web page sends a few more photos at once, to keep the server busy.

## 0.1.2 (2026-12-24)

- Fix: on many Windows PCs the web page's script was blocked, so the "Sort my photos" button never turned on. The server now sends the right file types itself instead of trusting the Windows registry.
- Fix: after one sort, the "Sort my photos" button stayed off, so you couldn't sort again (for example in Find people mode) without reloading.
- Web page: a line under the button says what's still needed, reference photos work without typing a name, the page matches the chosen mode after a reload, it says when a folder has no photos in it, an old save message no longer shows on new results, and "Group again" turns off once the face data is deleted after saving. Sorting again frees the previous session first, so a few runs in a row no longer hit the session limit.

## 0.1.1 (2026-12-24)

- Fix: the Docker image failed to build on the current Python base image. It now uses headless OpenCV and needs no system packages.
- Fix: the web version could start two face-model downloads at once on its first run. The model now loads once, before the server starts.
- Fix: import problems now show the real cause (often a missing OpenCV system library) instead of "InsightFace is not installed".
- New: `facefolders doctor` checks the install and runs a face-detection self-test.
- Change: people seen in 2 photos now get a folder by default (`--min-photos 2`, as in the web version).
- Change: Python 3.10 or newer is required, as the face model packages need it.
- Web page: clear message for photos the browser can't open (such as HEIC outside Safari), and correct "1 photo" wording.

## 0.1.0 (2026-12-23)

- `facefolders cluster`: group everyone in a photo folder into `person_001`, `person_002`... folders.
- `facefolders find`: copy the photos of named people from one or more reference photos each.
- InsightFace detection + ArcFace embeddings through ONNX Runtime, CPU or GPU.
- Per-photo face cache, resumable scans, `--dry-run`, `--link`, `manifest.csv`, face previews and `report.html`.
- Python API: `sort_by_people`, `find_people`, pluggable `Embedder`.
- Web version (`facefolders serve`, `pip install "facefolders[web]"`): originals stay in the browser, smaller copies are analysed in memory and dropped, session face data is deleted after use or 30 minutes. Dockerfile included.
- Safety: never overwrites existing files, refuses unsafe folder names and huge images, skips symlinks.
