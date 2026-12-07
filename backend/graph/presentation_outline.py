"""Build a citeable document/slide outline from authored PowerPoint structure."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re

from backend.graph.graph_builder import ApplyResult, GraphBuilder
from backend.graph.schema import ContentAttrs, Illustration, TopicAttrs
from backend.schemas import Chunk
from backend.utils.assets import slide_previews
from backend.utils.text import outline_signature


def presentation_sources(chunks: list[Chunk], mode: str = "outline") -> tuple[dict[str, list[Chunk]], list[Chunk]]:
    """Separate authored outlines from passages that need model extraction."""
    chunks = [chunk for chunk in chunks if not chunk.hidden_picture]
    if mode == "model":
        return {}, chunks
    if mode != "outline":
        raise ValueError("graph_extraction.powerpoint_mode must be outline or model.")
    by_source: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_source[chunk.source_id].append(chunk)
    decks = {source: group for source, group in by_source.items() if all(chunk.is_presentation_slide for chunk in group)}
    return decks, [chunk for chunk in chunks if chunk.source_id not in decks]


def _slide_text(passages: list[Chunk]) -> str:
    native = next((p for p in passages if p.metadata.get("content_kind") == "slide_text"), None)
    if native and len(native.text) >= 100:
        return native.text
    # A title alone is a weaker representation than the speaker's explanation
    # or recognized labels from the actual visual on a screenshot-based slide.
    for kind in ("notes", "picture"):
        for p in passages:
            if p.metadata.get("content_kind") == kind and (
                kind == "notes" or any(v.get("has_ocr") or v.get("has_vector_text") or v.get("has_description")
                                       for v in p.metadata.get("pictures", []) if isinstance(v, dict))
            ):
                return p.text
    return (native or passages[0]).text


def _excerpt_title(excerpt: str) -> str:
    # OCR reading order can start with single axis labels or "Picture 1".
    # Use a short phrase that actually occurs in the source as the outline label.
    for line in excerpt.splitlines():
        line = re.sub(r"^(?:Image OCR|Figure description|Source description|Embedded vector text):\s*", "", line.strip())
        if (2 <= len(line.split()) <= 16 and len(line) <= 140
                and not re.fullmatch(r"(?:Picture|Figure|Image|Object|Slide)\s+\d+", line, re.I)):
            return line
    return ""


def add_presentation_outlines(builder: GraphBuilder, decks: dict[str, list[Chunk]], result: ApplyResult,
                              processed_root: Path) -> None:
    processed_root = processed_root.resolve()
    for source, chunks in decks.items():
        filename = str(chunks[0].metadata["original_filename"])
        group_name = Path(filename).stem.replace("_", " ").strip() or filename
        # Identity is independent of display titles, which commonly repeat within
        # and across decks. Case-sensitive source IDs are stable on replacement.
        prefix = sha256(source.encode("utf-8")).hexdigest()[:24]
        root_key = f"topic:pptx:{prefix}"
        slides: dict[int, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            slides[chunk.metadata["slide_number"]].append(chunk)
        # Keep one representative reference per slide on the broad deck node.
        # The slide itself and its edge carry every original evidence ID.
        root = TopicAttrs(name=group_name[:500], summary=filename[:500],
                          source_ids=[passages[0].id for passages in slides.values()])
        if root_key in builder.graph:
            result.topics_merged += 1
        else:
            result.topics_added += 1
        builder.graph.add_node(root_key, **root.to_graph_dict())
        for number, passages in sorted(slides.items()):
            key = f"content:pptx:{prefix}:{number}"
            title = next((str(p.metadata["slide_title"]).strip() for p in passages if p.metadata.get("slide_title")), "")
            excerpt = _slide_text(passages)
            if not title:
                title = _excerpt_title(excerpt)
            name = f"Slide {number}" + (f" · {title}" if title else "")
            refs = [chunk.id for chunk in passages]
            preview = next((image for p in passages for image in slide_previews(p, processed_root, 1)), None)
            slide = ContentAttrs(
                name=name[:500], summary=excerpt[:450], raw_excerpt=excerpt, source_ids=refs,
                key_terms=[title[:500]] if title else [],
                illustration=Illustration(kind="image", hint=f"Figure from slide {number}") if preview else None,
                illustration_path="assets/" + preview.relative_to(processed_root).as_posix() if preview else None,
            )
            if key in builder.graph:
                result.contents_merged += 1
            else:
                result.contents_added += 1
            attrs = slide.to_graph_dict()
            builder.graph.add_node(key, **attrs, outline_signature=outline_signature(attrs, key))
            if builder.add_structural_edge(root_key, "HAS_CONTENT", key, source_chunk_ids=refs):
                result.structural_edges_added += 1
