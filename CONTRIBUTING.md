# Contributing to facefolders

Thanks for helping. Bug reports, ideas and pull requests are all welcome.

## Ways to help

- **Found a bug?** Open an issue using the bug report form. Include your OS, Python version, the command you ran and the output.
- **Have an idea?** Open a feature request first, so we can agree on the approach before you write code.
- **Security problem?** Don't open an issue. See [SECURITY.md](SECURITY.md).

## How changes get in

The `main` branch is protected. Nobody pushes to it directly, the maintainer included. Every change goes through a pull request that needs passing checks and an approving review.

1. Fork the repository and create a branch from `main`, for example `fix-heic-rotation`.
2. Set up a development install:

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev,web]"
   ```

3. Make your change, with tests.
4. Run the checks locally:

   ```bash
   ruff check src tests scripts
   bandit -q -r src scripts
   pytest
   ```

5. Open a pull request and fill in the template.

## Guidelines

- Keep pull requests small and focused on one thing.
- Add or update tests for any behaviour change. Most tests use the fake face model in `tests/conftest.py`, so they run in seconds.
- **Never commit real people's photos**, including in tests or docs. Generate test images (see `tests/conftest.py`) or use cartoon illustrations.
- Don't add telemetry or network calls. facefolders must keep working offline, apart from the one-time model download.
- Keep the privacy promises in `SECURITY.md` and the web page true. If a change affects what is stored or sent, update both.
- Be kind. See the [Code of Conduct](CODE_OF_CONDUCT.md).
