"""Allow ``python -m tripfaces``."""

from .cli import app

if __name__ == "__main__":  # pragma: no cover
    app(prog_name="tripfaces")
