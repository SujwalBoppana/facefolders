# Security policy

## Supported versions

Only the latest release of facefolders gets security fixes.

## Reporting a vulnerability

Please **don't open a public issue** for security problems.

Report them privately through GitHub: open the repository's **Security** tab and choose **Report a vulnerability**. Include what you found, how to reproduce it, and the version you used. You should get a reply within 7 days, and a fix or a plan within 30 days for confirmed issues. With your agreement, you'll be credited in the release notes.

## What facefolders does with your data

- **Command line and Python library:** everything runs on your own computer. Photos are read, never modified, and copied (or hard-linked with `--link`) into the output folder. Face data is cached in `~/.cache/facefolders/` (or `FACEFOLDERS_CACHE`); delete that folder to remove it.
- **Web version (`facefolders serve`):** the browser keeps the original photos and uploads only downscaled copies, one per request. The server reads each copy into memory, keeps only face boxes, scores and face embeddings for the session, and never writes images to disk or logs request bodies. Session data is deleted when the browser ends the session, and automatically after 30 minutes without activity (configurable with `--ttl`). It is also lost on any restart.
- If you host the web version, your hosting provider's own proxies and logs are outside facefolders' control. Use HTTPS, and check the provider's terms.

## Hardening already in place

- Folder names and photo paths are checked so nothing can be written outside the output folder.
- Existing files are never overwritten or deleted.
- Symlinked files are skipped when scanning.
- Images over 120 megapixels (50 megapixels in the web version) are refused, to block decompression bombs.
- The web server caps upload size, photos per session, open sessions overall and per client. It also sends a strict Content-Security-Policy, `no-store` caching and `frame-ancestors 'none'`.
- The face cache uses `numpy.load` without pickle support.
- CI runs ruff, bandit and the test suite, CodeQL scans the code, and Dependabot keeps dependencies up to date.
