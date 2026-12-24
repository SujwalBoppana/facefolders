"""facefolders: sort a folder of photos by the people in them, locally."""

from .cluster import Person, cluster_faces, match_reference
from .embedder import DetectedFace, Embedder, InsightFaceEmbedder
from .index import FaceIndex, FaceRecord, scan_folder
from .sorter import Result, Settings, embed_references, find_people, sort_by_people

__version__ = "0.1.1"

__all__ = [
    "DetectedFace",
    "Embedder",
    "FaceIndex",
    "FaceRecord",
    "InsightFaceEmbedder",
    "Person",
    "Result",
    "Settings",
    "cluster_faces",
    "embed_references",
    "find_people",
    "match_reference",
    "scan_folder",
    "sort_by_people",
    "__version__",
]
