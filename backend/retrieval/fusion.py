"""Combine ordered retrieval lists without comparing incompatible score scales."""

from collections import Counter
from collections.abc import Iterable
from itertools import zip_longest
from typing import TypeVar


def fuse_rankings(dense: list[str], keywords: list[str], limit: int) -> list[str]:
    scores: Counter[str] = Counter()
    for ranking in (dense, keywords):
        for rank, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] += 1 / (60 + rank)
    # Counter preserves first appearance, giving tied results a stable dense-first order.
    return [cid for cid, _ in scores.most_common(limit)]


_T = TypeVar("_T")


def interleave(groups: Iterable[list[_T]]) -> list[_T]:
    """Keep each paper's ranking stable, taking one passage per paper per round."""
    return [item for row in zip_longest(*groups) for item in row if item is not None]
