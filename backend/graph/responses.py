"""HTTP representations shared by full graph reads, edits and exploration."""

from typing import Literal

from pydantic import BaseModel, Field

from backend.graph.schema import Illustration, NodeType
from backend.utils.associations import AssociationSupport, association_id


class GraphNodeResponse(BaseModel):
    """
    Rich node payload for the frontend. Different fields are populated
    depending on node_type — the frontend reads the ones it needs.
    """

    id: str
    name: str
    node_type: NodeType
    source_ids: list[str] = Field(default_factory=list)
    title: str | None = None
    body: str | None = None
    x: float | None = None
    y: float | None = None
    # Topic / Subtopic
    summary: str | None = None
    scope: Literal["broad", "narrow"] | None = None
    illustration: Illustration | None = None
    parent_topic_keys: list[str] = Field(default_factory=list)
    # Content
    content_type: str | None = None
    parent_subtopic_keys: list[str] = Field(default_factory=list)
    raw_excerpt: str | None = None
    key_terms: list[str] = Field(default_factory=list)
    illustration_path: str | None = None
    # Frontend selection state — returned as `false` from the API; the
    # frontend mutates client-side.
    highlighted: bool = False


class GraphEdgeResponse(BaseModel):
    id: str
    source: str
    target: str
    relation: str
    label: str | None = None
    confidence: float | None = None
    source_chunk_ids: list[str] = Field(default_factory=list)
    supports: list[AssociationSupport] = Field(default_factory=list)
    highlighted: bool = False


class GraphResponse(BaseModel):
    nodes: list[GraphNodeResponse]
    edges: list[GraphEdgeResponse]
    association_version: Literal[1] = 1


def edge_id(source: str, target: str, relation: str) -> str:
    if relation == "RELATED_TO":
        return association_id(source, target)
    return f"{source}__{relation}__{target}"


def node_response(node_id: str, attrs: dict) -> GraphNodeResponse:
    illustration = attrs.get("illustration")
    illustration_payload = (
        Illustration(**illustration)
        if isinstance(illustration, dict)
        else None
    )
    return GraphNodeResponse(
        id=node_id,
        name=attrs.get("name", node_id),
        node_type=attrs.get("node_type", "content"),
        source_ids=list(attrs.get("source_ids", [])),
        title=attrs.get("title"), body=attrs.get("body"), x=attrs.get("x"), y=attrs.get("y"),
        summary=attrs.get("summary"),
        scope=attrs.get("scope"),
        illustration=illustration_payload,
        parent_topic_keys=list(attrs.get("parent_topic_keys", [])),
        content_type=attrs.get("content_type"),
        parent_subtopic_keys=list(attrs.get("parent_subtopic_keys", [])),
        raw_excerpt=attrs.get("raw_excerpt") or None,
        key_terms=list(attrs.get("key_terms", [])),
        illustration_path=attrs.get("illustration_path"),
    )


def edge_response(source: str, target: str, attrs: dict) -> GraphEdgeResponse:
    relation = attrs.get("relation", "")
    confidence = attrs.get("confidence") if relation == "RELATED_TO" else None
    return GraphEdgeResponse(
        id=edge_id(source, target, relation),
        source=source,
        target=target,
        relation=relation,
        label=None,
        confidence=confidence,
        source_chunk_ids=list(attrs.get("source_chunk_ids", [])),
        supports=list(attrs.get("supports", [])) if relation == "RELATED_TO" else [],
    )
