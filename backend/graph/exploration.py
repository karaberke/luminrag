"""Bounded read projections for browsing the workspace's concept graph."""

from array import array
from collections.abc import Iterator
from itertools import combinations_with_replacement
from typing import Annotated, Literal

import networkx as nx
from pydantic import BaseModel, Field

from backend.graph.responses import GraphEdgeResponse, GraphNodeResponse, GraphResponse, edge_id
from backend.graph.schema import GraphReference, MAX_GRAPH_NAME, STRUCTURAL_RELATIONS
from backend.native import canonical_topic_edges
from backend.utils.associations import association_pair

MAX_PAGE_SIZE = 60
PREVIEW_CHARS = 240


class MissingGraphNode(KeyError):
    """A requested focus is missing or is a hidden evidence node."""


class _PageRequest(BaseModel):
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=24, ge=1, le=MAX_PAGE_SIZE)


class TopicsRequest(_PageRequest):
    view: Literal["topics"]


class SearchRequest(_PageRequest):
    view: Literal["search"]
    query: str = Field(default="", max_length=MAX_GRAPH_NAME)


class FocusRequest(_PageRequest):
    view: Literal["topic", "concept"]
    node_id: GraphReference


class AnswerRequest(_PageRequest):
    view: Literal["answer"]
    hops: list[GraphReference] = Field(max_length=30_000)


ExploreRequest = Annotated[
    TopicsRequest | SearchRequest | FocusRequest | AnswerRequest,
    Field(discriminator="view"),
]


class ExplorePage(GraphResponse):
    offset: int
    total: int
    has_more: bool
    child_counts: dict[str, int]
    edge_total: int


class TopicMapNode(BaseModel):
    id: str
    name: str


class TopicMap(BaseModel):
    nodes: list[TopicMapNode]
    edges: list[tuple[int, int]]


def has_visible_nodes(graph: nx.MultiDiGraph) -> bool:
    return any(kind != "chunk_ref" for _, kind in graph.nodes.data("node_type"))


def _children(graph: nx.MultiDiGraph, parent: str) -> Iterator[str]:
    for child in graph.successors(parent):
        if child == parent or graph.nodes[child].get("node_type") == "chunk_ref":
            continue
        for edge in graph.get_edge_data(parent, child).values():
            if edge.get("relation") in STRUCTURAL_RELATIONS:
                yield child
                break


def _name_key(graph: nx.MultiDiGraph, node: str) -> tuple[str, str]:
    return graph.nodes[node].get("name", node).casefold(), node


def _topic_ids(graph: nx.MultiDiGraph) -> list[str]:
    topics = (key for key, kind in graph.nodes.data("node_type") if kind == "topic")
    return sorted(topics, key=lambda key: _name_key(graph, key))


def topic_map(graph: nx.MultiDiGraph | None) -> TopicMap:
    """The full topic layer, with each connection indexed into the ordered node array."""
    if graph is None:
        return TopicMap(nodes=[], edges=[])
    topics = _topic_ids(graph)
    indices = {key: i for i, key in enumerate(topics)}
    endpoints = array("I")
    for source, i in indices.items():
        for target in graph.successors(source):
            j = indices.get(target)
            if j is not None:
                endpoints.append(i)
                endpoints.append(j)
    return TopicMap.model_validate({
        "nodes": ({"id": key, "name": graph.nodes[key].get("name", key)} for key in topics),
        "edges": canonical_topic_edges(endpoints),
    })


def _link_rank(relation: str, confidence: float | None) -> tuple[bool, float]:
    # Hierarchy links carry explicit structure. Semantic links rank by confidence.
    return relation not in STRUCTURAL_RELATIONS, -(confidence or 0)


def _neighbors(graph: nx.MultiDiGraph, focus: str) -> list[str]:
    ranks = {}
    for adjacent in (graph.pred[focus], graph.succ[focus]):
        for node, edges in adjacent.items():
            if node == focus or graph.nodes[node].get("node_type") == "chunk_ref":
                continue
            rank = min(_link_rank(attrs["relation"], attrs.get("confidence")) for attrs in edges.values())
            if node not in ranks or rank < ranks[node]:
                ranks[node] = rank
    return sorted(ranks, key=lambda node: (ranks[node], _name_key(graph, node)))


def _ordered_ids(graph: nx.MultiDiGraph, request: ExploreRequest) -> list[str]:
    if isinstance(request, AnswerRequest):
        return [key for key in dict.fromkeys(request.hops)
                if key in graph and graph.nodes[key].get("node_type") != "chunk_ref"]
    if isinstance(request, FocusRequest):
        node = request.node_id
        if node not in graph or graph.nodes[node].get("node_type") == "chunk_ref":
            raise MissingGraphNode(node)
        if request.view == "concept":
            return _neighbors(graph, node)
        return sorted(_children(graph, node), key=lambda key: (
            graph.nodes[key].get("node_type") != "subtopic", _name_key(graph, key)
        ))
    if isinstance(request, TopicsRequest):
        return _topic_ids(graph)

    query = request.query.strip().casefold()
    matches = []
    for key, attrs in graph.nodes(data=True):
        if attrs.get("node_type") == "chunk_ref":
            continue
        name, _ = _name_key(graph, key)
        title = (attrs.get("title") or "").casefold()
        if not query or query in (name, title):
            rank = 0
        elif name.startswith(query) or title.startswith(query):
            rank = 1
        elif query in name or query in title:
            rank = 2
        else:
            continue
        matches.append((rank, name, key))
    return [key for _, _, key in sorted(matches)]


def _page_edges(graph: nx.MultiDiGraph, nodes: list[str], view: str) -> tuple[list[GraphEdgeResponse], int]:
    if view in ("topics", "search") or not nodes:
        return [], 0
    focus = nodes[0]
    pairs = combinations_with_replacement(nodes, 2) if view == "answer" else ((focus, neighbor) for neighbor in nodes[1:])
    candidates = {}
    for left, right in pairs:
        for source, target in ((left, right), (right, left)):
            for attrs in graph.get_edge_data(source, target, default={}).values():
                relation = attrs.get("relation", "")
                if view == "topic" and (source != focus or relation not in STRUCTURAL_RELATIONS):
                    continue
                ends = association_pair(source, target) if relation == "RELATED_TO" else (source, target)
                key = (*ends, relation)
                confidence = attrs.get("confidence") if relation == "RELATED_TO" else None
                if key not in candidates or (confidence or 0) > (candidates[key] or 0):
                    candidates[key] = confidence

    # Keep a spanning forest first so clipping a dense answer never disconnects
    # concepts that can be linked using the nodes on this page.
    components = nx.utils.UnionFind(nodes)
    spanning, extra = [], []
    for key in sorted(candidates, key=lambda key: (_link_rank(key[2], candidates[key]), key)):
        source, target, _ = key
        if components[source] == components[target]:
            extra.append(key)
        else:
            components.union(source, target)
            spanning.append(key)
    edges = [
        GraphEdgeResponse(id=edge_id(source, target, relation), source=source, target=target,
                          relation=relation, confidence=candidates[source, target, relation])
        for source, target, relation in (spanning + extra)[:2 * len(nodes)]
    ]
    return edges, len(candidates)


def explore(graph: nx.MultiDiGraph | None, request: ExploreRequest) -> ExplorePage:
    if graph is None:
        graph = nx.MultiDiGraph()
    candidates = _ordered_ids(graph, request)
    page_ids = candidates[request.offset:request.offset + request.limit]
    if isinstance(request, FocusRequest):
        page_ids.insert(0, request.node_id)

    nodes, counts = [], {}
    for key in page_ids:
        attrs = graph.nodes[key]
        kind = attrs.get("node_type", "content")
        if kind in ("topic", "subtopic"):
            if request.view == "topic" and key == request.node_id:
                counts[key] = len(candidates)
            else:
                counts[key] = sum(1 for _ in _children(graph, key))
        summary = attrs.get("summary") or attrs.get("raw_excerpt") or attrs.get("body") or ""
        nodes.append(GraphNodeResponse(id=key, name=attrs.get("name", key), node_type=kind,
                                       summary=summary[:PREVIEW_CHARS], source_ids=[]))
    edges, edge_total = _page_edges(graph, page_ids, request.view)
    return ExplorePage(nodes=nodes, edges=edges, offset=request.offset, total=len(candidates),
                       has_more=request.offset + request.limit < len(candidates),
                       child_counts=counts, edge_total=edge_total)
