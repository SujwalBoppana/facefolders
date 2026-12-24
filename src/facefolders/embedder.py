"""Face detection + embedding backends.

The rest of the package only talks to the :class:`Embedder` protocol, so a
different model (or a fake one in tests) can be dropped in without touching the
clustering or file-copying code.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


@dataclass
class DetectedFace:
    """One face found in an image.

    ``bbox`` is ``(x1, y1, x2, y2)`` in the coordinates of the image that was
    passed to :meth:`Embedder.detect`. ``embedding`` is L2-normalised, so the
    dot product of two embeddings is their cosine similarity.
    """

    bbox: tuple[float, float, float, float]
    score: float
    embedding: np.ndarray

    @property
    def size(self) -> float:
        """Shorter side of the face box, in pixels."""
        x1, y1, x2, y2 = self.bbox
        return float(min(x2 - x1, y2 - y1))


class Embedder(Protocol):
    """Anything that can find faces in a BGR image and embed them."""

    name: str

    def detect(self, image: np.ndarray) -> list[DetectedFace]:  # pragma: no cover
        """Return every face found in a BGR uint8 image."""
        raise NotImplementedError


def normalise(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class InsightFaceEmbedder:
    """InsightFace detector (RetinaFace/SCRFD) + ArcFace recogniser via ONNX Runtime.

    The model pack (``buffalo_l`` by default, ~280 MB) downloads to
    ``~/.insightface`` on first use. ``buffalo_s`` is smaller and faster but a
    little less accurate.
    """

    def __init__(
        self,
        model: str = "buffalo_l",
        det_size: int = 640,
        gpu: bool = False,
        providers: Sequence[str] | None = None,
    ) -> None:
        self.model = model
        self.det_size = det_size
        self.gpu = gpu
        self._providers = list(providers) if providers else None
        self._app = None

    @property
    def name(self) -> str:
        return f"insightface:{self.model}:{self.det_size}"

    def _choose_providers(self) -> list[str]:
        if self._providers:
            return self._providers
        import onnxruntime as ort

        available = ort.get_available_providers()
        chosen: list[str] = []
        if self.gpu:
            for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "DmlExecutionProvider"):
                if p in available:
                    chosen.append(p)
        chosen.append("CPUExecutionProvider")
        return chosen

    def _load(self):
        if self._app is not None:
            return self._app
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "InsightFace is not installed. Run: pip install insightface onnxruntime"
            ) from exc
        providers = self._choose_providers()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            app = FaceAnalysis(
                name=self.model,
                providers=providers,
                allowed_modules=["detection", "recognition"],
            )
            app.prepare(
                ctx_id=0 if providers[0] != "CPUExecutionProvider" else -1,
                det_size=(self.det_size, self.det_size),
            )
        self._app = app
        return app

    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        app = self._load()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # skimage deprecation noise in face_align
            faces = app.get(image)
        out = []
        for f in faces:
            x1, y1, x2, y2 = (float(v) for v in f.bbox)
            out.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    score=float(f.det_score),
                    embedding=normalise(f.normed_embedding),
                )
            )
        return out
