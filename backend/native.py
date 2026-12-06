"""Bindings for LuminRAG's Rust kernels. Source checkouts can run without a build."""

import ctypes
import logging
import struct
import sys
from array import array
from collections.abc import Iterable
from itertools import groupby
from pathlib import Path

import numpy as np


def _load():
    filename = {"win32": "lumin_native.dll", "darwin": "liblumin_native.dylib"}.get(sys.platform, "liblumin_native.so")
    backend_dir = Path(__file__).resolve().parent
    for path in (backend_dir / filename, backend_dir.parent / "native" / "target" / "release" / filename):
        if path.is_file():
            try:
                library = ctypes.CDLL(str(path))
                rank = library.lumin_top_k_v1
            except (OSError, AttributeError) as exc:
                logging.getLogger(__name__).warning("Could not load native kernels from %s: %s", path, exc)
                continue
            rank.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
            rank.restype = ctypes.c_bool
            topic_edges = getattr(library, "lumin_topic_edges_v1", None)
            if topic_edges is not None:
                topic_edges.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                topic_edges.restype = ctypes.c_size_t
            return library
    return None


_library = _load()


def canonical_topic_edges(endpoints: array) -> Iterable[tuple[int, int]]:
    """Sort and deduplicate undirected pairs. The native path reuses the input buffer."""
    if endpoints.typecode != "I" or len(endpoints) % 2:
        raise ValueError("Expected pairs of unsigned topic indices.")
    normalize = getattr(_library, "lumin_topic_edges_v1", None)
    if normalize is None or endpoints.itemsize != 4:
        values = iter(endpoints)
        ordered = sorted((a, b) if a <= b else (b, a) for a, b in zip(values, values))
        return (edge for edge, _ in groupby(ordered))
    count = len(endpoints) // 2
    unique = normalize(endpoints.buffer_info()[0], count)
    if unique > count:
        raise ValueError("Invalid native topic edge buffer.")
    # Both the C ABI and '=' use native byte order with 32-bit endpoints.
    return struct.iter_unpack("=II", memoryview(endpoints)[:2 * unique])


def top_k_rows(scores: np.ndarray, k: int) -> np.ndarray:
    """Return the k highest-scoring rows, breaking equal scores by input order."""
    if scores.ndim != 1 or not 0 <= k <= len(scores):
        raise ValueError("Invalid score array or result count.")
    if k == 0:
        return np.empty(0, dtype=np.uintp)
    scores = np.require(scores, dtype=np.float32, requirements=["C", "A"])
    if _library is not None:
        rows = np.empty(k, dtype=np.uintp)
        if not _library.lumin_top_k_v1(scores.ctypes.data, scores.size, rows.ctypes.data, k):
            raise ValueError("Vector search produced a non-finite score.")
        return rows
    if not np.isfinite(scores).all():
        raise ValueError("Vector search produced a non-finite score.")
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    higher = np.flatnonzero(scores > cutoff)
    ties = np.flatnonzero(scores == cutoff)[:k - len(higher)]
    rows = np.concatenate((higher, ties))
    return rows[np.lexsort((rows, -scores[rows]))]
