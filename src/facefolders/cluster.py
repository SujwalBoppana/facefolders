"""Group faces into people, and match faces against reference photos."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .embedder import normalise


@dataclass
class Person:
    """One group of faces believed to be the same person."""

    name: str
    face_ids: list[int]
    photos: list[str] = field(default_factory=list)
    centroid: np.ndarray | None = None


def cluster_faces(
    embeddings: np.ndarray,
    photos_of_faces: list[str],
    threshold: float = 0.55,
    min_photos: int = 2,
    prefix: str = "person_",
) -> tuple[list[Person], np.ndarray]:
    """Cluster face embeddings with average-linkage agglomerative clustering.

    ``threshold`` is the cosine *distance* (``1 - similarity``) under which two
    groups merge. With ArcFace embeddings, the same person usually sits below
    ~0.5 and different people above ~0.8, so 0.5-0.6 is a good range; lower it
    if different people get mixed, raise it if one person is split up.

    Average linkage avoids the "chaining" of single-linkage methods such as
    DBSCAN, where one blurry face can glue two people together.

    Groups that appear in fewer than ``min_photos`` distinct photos are treated
    as unknown (label ``-1``); these are usually strangers in the background.

    Returns the people (largest first, named ``person_001``...) and a label per
    face (index into the people list, or -1).
    """
    n = len(embeddings)
    labels = np.full(n, -1, dtype=int)
    if n == 0:
        return [], labels
    if n == 1:
        raw = np.zeros(1, dtype=int)
    else:
        from sklearn.cluster import AgglomerativeClustering

        model = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=threshold,
        )
        raw = model.fit_predict(embeddings)

    groups: dict[int, list[int]] = {}
    for face_id, lab in enumerate(raw):
        groups.setdefault(int(lab), []).append(face_id)

    candidates = []
    for face_ids in groups.values():
        photos = sorted({photos_of_faces[i] for i in face_ids})
        if len(photos) >= min_photos:
            candidates.append((face_ids, photos))
    # Largest group first; ties broken by first photo for stable naming.
    candidates.sort(key=lambda c: (-len(c[1]), c[1][0]))

    people: list[Person] = []
    width = max(3, len(str(len(candidates))))
    for idx, (face_ids, photos) in enumerate(candidates):
        centroid = normalise(embeddings[face_ids].mean(axis=0))
        people.append(
            Person(
                name=f"{prefix}{idx + 1:0{width}d}",
                face_ids=sorted(face_ids),
                photos=photos,
                centroid=centroid,
            )
        )
        labels[face_ids] = idx
    return people, labels


@dataclass
class Match:
    face_id: int
    similarity: float


def match_reference(
    embeddings: np.ndarray,
    references: np.ndarray,
    threshold: float = 0.4,
) -> list[Match]:
    """Find faces that look like any of the reference embeddings.

    ``threshold`` is the cosine *similarity* a face needs with its best
    reference. ArcFace scores for the same person are usually above ~0.4 and
    for different people below ~0.25. Giving several reference photos (front,
    side, sunglasses) helps more than lowering the threshold.
    """
    if len(embeddings) == 0 or len(references) == 0:
        return []
    sims = embeddings @ references.T  # (faces, refs); embeddings are unit length
    best = sims.max(axis=1)
    return [Match(int(i), float(best[i])) for i in np.flatnonzero(best >= threshold)]
