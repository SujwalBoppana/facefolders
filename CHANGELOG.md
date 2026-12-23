# Changelog

## 0.1.0 (2026-12-23)

- `facefolders cluster`: group everyone in a photo folder into `person_001`, `person_002`... folders.
- `facefolders find`: copy the photos of named people from one or more reference photos each.
- InsightFace detection + ArcFace embeddings through ONNX Runtime, CPU or GPU.
- Per-photo face cache, resumable scans, `--dry-run`, `--link`, `manifest.csv`, face previews and `report.html`.
- Python API: `sort_by_people`, `find_people`, pluggable `Embedder`.
- Web version (`facefolders serve`, `pip install "facefolders[web]"`): originals stay in the browser, smaller copies are analysed in memory and dropped, session face data is deleted after use or 30 minutes. Dockerfile included.
- Safety: never overwrites existing files, refuses unsafe folder names and huge images, skips symlinks.
