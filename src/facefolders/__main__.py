"""Allow ``python -m facefolders``."""

from .cli import app

if __name__ == "__main__":  # pragma: no cover
    app(prog_name="facefolders")
