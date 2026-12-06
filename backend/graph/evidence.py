"""Passage references attached to a concept in current and legacy graphs."""

from __future__ import annotations

from collections.abc import Iterator

import networkx as nx


def iter_evidence_refs(graph: nx.MultiDiGraph, node_key: str) -> Iterator[str]:
    """Yield inline IDs followed by incoming legacy chunk links, in graph order."""
    for ref in graph.nodes[node_key].get("source_ids") or ():
        if isinstance(ref, str):
            yield ref
    for source, _, data in graph.in_edges(node_key, data=True):
        if data.get("relation") == "EVIDENCE_OF" and graph.nodes[source].get("node_type") == "chunk_ref":
            yield source


def node_evidence_refs(graph: nx.MultiDiGraph, node_key: str, limit: int | None = None) -> list[str]:
    """Return distinct references in order, including IDs absent from the store."""
    refs: dict[str, None] = {}
    if limit is not None and limit <= 0:
        return []
    for ref in iter_evidence_refs(graph, node_key):
        refs[ref] = None
        if limit is not None and len(refs) >= limit:
            break
    return list(refs)
