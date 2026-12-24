"""Search explicitly requested, one-based PDF pages before ranking passages."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from backend.retrieval.named_pdf import match_pdf_title
from backend.retrieval.pdf_sections import section_in_passages
from backend.schemas import Chunk

if TYPE_CHECKING:
    import numpy as np

    from backend.db.document_store import DocumentStore
    from backend.retrieval.vector_retriever import VectorIndex


_LABEL = r"(?:pages?\b|pp?\.)"
_NUMBER = r"\d{1,7}(?!\w|\.\d)"
_PAGES = re.compile(
    rf"\b{_LABEL}\s*(?:(?:#|numbers?\b|nos?\.)\s*)?(?P<first>{_NUMBER})"
    rf"(?:\s*(?:[-–—−]|to\b|through\b)\s*(?:{_LABEL}\s*)?(?P<last>{_NUMBER}))?",
    re.I,
)
_MORE_PAGES = re.compile(rf"\s*(?:,|&|/|and\b|or\b|vs\.?|[-–—−])\s*(?:{_LABEL}\s*)?\d", re.I)
_SLIDE = re.compile(r"\b(?:slides?|pptx|presentation)\b", re.I)
_OPEN_RANGE = re.compile(r"\b(?:before|after|except|excluding|until|up to|starting (?:at|on))\s*$", re.I)


def requested_pages(query: str) -> tuple[int, int] | None:
    """A single physical page or contiguous range. (0, 0) means an unsupported location."""
    match = _PAGES.search(query)
    if not match or (_SLIDE.search(query) and not re.search(r"\.pdf\b", query, re.I)) or _PAGES.search(query, match.end()):
        return None
    if _OPEN_RANGE.search(query[:match.start()]) or _MORE_PAGES.match(query, match.end()):
        return None
    first, last = int(match["first"]), int(match["last"] or match["first"])
    # The extractor records file order only. Page labels in a printed edition
    # can have arbitrary offsets and numbering, especially in the front matter.
    if first < 1 or last < first or re.search(r"\bprinted\s*$", query[:match.start()], re.I):
        return (0, 0)
    return first, last


def has_page_request(query: str) -> bool:
    return requested_pages(query) is not None


def page_view(chunk: Chunk, lo: int, hi: int, first: int, last: int) -> Chunk | None:
    """Use one contiguous, exact excerpt. Keep quote offsets local to the returned text."""
    if first <= lo and hi <= last:
        return chunk
    spans = chunk.metadata.get("page_spans")
    if not isinstance(spans, list):
        return None
    selected = []
    prev_end, prev_page = 0, lo
    for span in spans:
        if not isinstance(span, (list, tuple)) or len(span) != 3 or not all(type(x) is int for x in span):
            return None
        start, end, page = span
        if not (prev_end <= start < end <= len(chunk.text) and prev_page <= page <= hi):
            return None
        if first <= page <= last:
            if selected and chunk.text[prev_end:start].strip():
                return None
            selected.append((start, end, page))
        prev_end, prev_page = end, page
    if not selected:
        return None
    offset = selected[0][0]
    text = chunk.text[offset:selected[-1][1]]
    metadata = dict(chunk.metadata, page_start=selected[0][2], page_end=selected[-1][2], char_count=len(text),
                    page_spans=[[a - offset, b - offset, page] for a, b, page in selected])
    if "page_number" in metadata:
        metadata["page_number"] = metadata["page_start"]
    return chunk.model_copy(update={"text": text, "metadata": metadata})


def located_pdf_pages(query: str, index: VectorIndex, store: DocumentStore, top_k: int,
                      *, query_vector: np.ndarray | None = None, source_id: str | None = None,
                      across_files: bool = False, references: tuple[str, ...] = ()) -> list[Chunk] | None:
    """None delegates to normal retrieval. An empty list keeps an unavailable location empty."""
    pages = requested_pages(query)
    if pages is None or not store.has_pdf():
        return None
    first, last = pages
    if not first or top_k <= 0:
        return []
    if source_id is None and not across_files:
        paper = match_pdf_title(query, store.source_filenames())
        if not paper and re.search(r"\.pdf\b", query, re.I):
            return []
        source_id = paper.source_id if paper else None
    locations = {cid: (sid, lo, hi) for cid, sid, lo, hi in store.pdf_page_candidates(first, last, source_id)}
    if not locations:
        return []
    hits = index.search(query, len(locations), allowed_ids=set(locations), query_vector=query_vector)
    # A long page or one prolific paper must not consume the whole shortlist.
    # Search only indexed rows and read a bounded number of passage bodies.
    leaders = {}
    for cid, _ in hits:
        sid, lo, _ = locations[cid]
        leaders.setdefault((sid, max(first, lo)), cid)
    candidates = dict.fromkeys(cid for cid in references if cid in locations)
    candidates.update(dict.fromkeys(leaders.values()))
    candidates.update(dict.fromkeys(cid for cid, _ in hits))
    views = []
    for chunk in store.get_chunks_by_ids(list(candidates)[:max(32, top_k)]):
        sid, lo, hi = locations[chunk.id]
        if chunk.modality == "pdf" and chunk.source_id == sid:
            view = page_view(chunk, lo, hi, first, last)
            if view and view.text.strip():
                views.append(view)
    if references:
        views = [c.model_copy(update={"pdf_match": "reference"}) if c.id in references else c for c in views]
    elif section := section_in_passages(query, views):
        views = [c.model_copy(update={"pdf_match": "section"}) for c in views if c.id == section] + [
            c for c in views if c.id != section
        ]
    return views[:top_k]
