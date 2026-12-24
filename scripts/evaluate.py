"""Measure clustering quality on a labelled folder and suggest a threshold.

The folder needs one subfolder per person, each with photos of only that
person (for example the LFW dataset unpacked: ``lfw/George_W_Bush/*.jpg``).

    python scripts/evaluate.py path/to/labelled --thresholds 0.4 0.5 0.55 0.6 0.7

For each threshold it prints pairwise precision (how often two faces put in
the same folder really are the same person), recall (how often two faces of
the same person end up together), F1, and how many folders were made.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from facefolders import InsightFaceEmbedder, cluster_faces, scan_folder


def pairwise_scores(truth: list[str], labels: np.ndarray) -> tuple[float, float, float]:
    """Pairwise precision/recall/F1. Unclustered faces (-1) count as singletons."""
    labels = labels.copy()
    next_id = labels.max() + 1 if len(labels) else 0
    for i in np.flatnonzero(labels < 0):
        labels[i] = next_id
        next_id += 1

    def pairs(counter: Counter) -> int:
        return sum(c * (c - 1) // 2 for c in counter.values())

    tp = pairs(Counter(zip(truth, labels.tolist(), strict=True)))
    pred = pairs(Counter(labels.tolist()))
    true = pairs(Counter(truth))
    precision = tp / pred if pred else 1.0
    recall = tp / true if true else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.4, 0.5, 0.55, 0.6, 0.7])
    ap.add_argument("--model", default="buffalo_l")
    ap.add_argument("--min-photos", type=int, default=1)
    args = ap.parse_args()

    index, stats = scan_folder(args.folder, InsightFaceEmbedder(model=args.model))
    # Keep only the largest face per photo, so the label is unambiguous.
    best: dict[str, int] = {}
    for i, f in enumerate(index.faces):
        if f.photo not in best or f.size > index.faces[best[f.photo]].size:
            best[f.photo] = i
    keep = sorted(best.values())
    emb = index.embeddings[keep]
    photos = [index.faces[i].photo for i in keep]
    truth = [p.split("/")[0] for p in photos]
    print(f"{stats.total} photos, {len(keep)} with a face, {len(set(truth))} people\n")
    print(f"{'threshold':>9}  {'precision':>9}  {'recall':>6}  {'F1':>5}  folders")
    for t in args.thresholds:
        people, labels = cluster_faces(emb, photos, threshold=t, min_photos=args.min_photos)
        p, r, f1 = pairwise_scores(truth, labels)
        print(f"{t:>9.2f}  {p:>9.3f}  {r:>6.3f}  {f1:>5.3f}  {len(people)}")


if __name__ == "__main__":
    main()
