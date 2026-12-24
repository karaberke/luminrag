"""Resolve explicit formal statement labels against bounded, original PDF passages."""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, NamedTuple

from backend.retrieval.named_pdf import match_pdf_title, pdf_heading
from backend.retrieval.pdf_pages import page_view, requested_pages

if TYPE_CHECKING:
    from backend.db.document_store import DocumentStore
    from backend.retrieval.vector_retriever import VectorIndex


_KINDS = {
    "theorem": r"theorem|thm\.?", "lemma": r"lemma|lem\.?", "proposition": r"proposition|prop\.?",
    "definition": r"definition|def\.?", "assumption": r"assumptions?", "equation": r"equation|eq\.?",
}
_NUMBER = r"(?:[a-z]\.?)?\d{1,4}(?:\.\d{1,4}){0,3}(?!\w|\.\d)"
_LABEL = rf"(?:\(\s*{_NUMBER}\s*\)|{_NUMBER})"
_QUERY = re.compile(rf"\b({'|'.join(_KINDS.values())})(?![a-z])\s*#?\s*({_LABEL})", re.I)
_RANGE = re.compile(rf"\s*(?:[-–—−]|through\b|to\b)\s*({_LABEL})", re.I)
_MORE = re.compile(rf"\s*(?:and|or|,|&|/|[-–—−]|through\b|to\b)\s*{_LABEL}", re.I)
_REFERENCE = re.compile(r"\b(?:of|by|using|from|apply|see|in|prove|via|under|with|and|or|as|recall|eq\.?)\s*$", re.I)
_MATH = re.compile(r"[=≈≠≤≥∈∝∼≡±∑∫√⟨⟩∏×<>]")
_PROSE = re.compile(r"\b[a-z]{2,}[ \t]+[a-z]{2,}$", re.I)
_MAX_ROWS = 2048
_MAX_CHARS = 2_000_000


def _request(query: str) -> tuple[str, tuple[str, ...]] | None:
    text = unicodedata.normalize("NFKC", query).casefold()
    match = _QUERY.search(text)
    if not match or _QUERY.search(text, match.end()):
        return None
    kind = next(k for k, pattern in _KINDS.items() if re.fullmatch(pattern, match[1]))
    label = match[2].strip("() ")
    tail = text[match.end():]
    interval = _RANGE.match(tail)
    if _MORE.match(tail, interval.end() if interval else 0):
        return None
    if not interval:
        return kind, (label,)
    end = interval[1].strip("() ")
    if kind != "assumption" or not re.fullmatch(r"[a-z]\d+", label) or not re.fullmatch(label[0] + r"\d+", end):
        return None
    first, last = int(label[1:]), int(end[1:])
    if not first < last <= first + 11:
        return None
    return kind, tuple(f"{label[0]}{i}" for i in range(first, last + 1))


def has_reference(query: str) -> bool:
    return _request(query) is not None


def _statement(kind: str, labels: tuple[str, ...]) -> re.Pattern:
    number = "(?P<label>" + "|".join(map(re.escape, labels)) + r")(?!\w|\.\d)"
    prefix = rf"(?:{_KINDS[kind]})[ \t]*"
    if kind == "equation":
        # A tag after the display or an explicit label before the formula.
        return re.compile(
            rf"(?:(?P<named>^[ \t]*{prefix}\(?)|\([ \t]*){number}[ \t]*(?(named)\)?[.:]|\)[ \t]*$)",
            re.M | re.I,
        )
    # Parenthesized labels without a kind are common in lists of assumptions.
    if kind == "assumption" and labels[0][0].isalpha():
        prefix = rf"(?:{prefix}|(?=\(|[a-z]\d+[.:]))"
    return re.compile(
        rf"^[ \t]*{prefix}\(?{number}(?:\)|[.:–—]|[ \t]*\([^\n]{{1,180}}\)[.:]?|[ \t]*$|[ \t]+(?-i:(?=[A-Z])))",
        re.M | re.I,
    )


class _Hit(NamedTuple):
    cid: str
    offset: int
    neighbor: int  # -1 for a split display, +1 for a statement split just after its label


class _Passage(NamedTuple):
    text: str
    start: int | None
    end: int | None


def _matches(cid: str, text: str, pattern: re.Pattern, kind: str):
    text = unicodedata.normalize("NFKC", text)
    for match in pattern.finditer(text):
        before = text[max(0, match.start() - 240):match.start()].rstrip()
        if _REFERENCE.search(before):
            continue
        if kind == "equation":
            # Equation tags follow displayed mathematics, unlike prose citations.
            if match["named"]:
                if _MATH.search(text[match.end():match.end()+240].lstrip().partition("\n")[0]):
                    yield match["label"].casefold(), _Hit(cid, match.start(), 0)
                continue
            last_line = before.rpartition("\n")[2]
            if _PROSE.search(last_line):
                continue
            if _MATH.search(before) and (_MATH.search(last_line) or not re.search(r"[a-z]{3,}$", before, re.I)):
                yield match["label"].casefold(), _Hit(cid, match.start(), 0)
            elif match.start() < 120 and not re.search(r"[a-z]{3,}", before, re.I):
                yield match["label"].casefold(), _Hit(cid, match.start(), -1)
            continue
        after = text[match.end():match.end()+240].lstrip()
        if after.startswith((",", ";")) or re.match(r"(?:and|or|implies|states|shows|is|was)\b", after, re.I):
            continue
        if re.match(r"[^\n]{0,180}(?:\.[ \t]*){3,}\d+[ \t]*(?:\n|$)", after):
            continue
        yield match["label"].casefold(), _Hit(cid, match.start(), int(not after.strip(".: ")))


def _evidence(hits: list[_Hit], source_id: str, store: DocumentStore, views: dict[str, _Passage]) -> list[str]:
    """Resolve split statements in the stored PDF order, even after a vector index rebuild."""
    if len(hits) == 1 and not hits[0].neighbor:
        return [hits[0].cid]
    ids = [cid for cid, _ in store.pdf_passage_texts(source_id)]
    order = {cid: i for i, cid in enumerate(ids)}
    if any(hit.cid not in order for hit in hits):
        return []
    positions = [(order[hit.cid], hit.offset) for hit in hits]
    if positions != sorted(positions):
        return []
    first = positions[0][0] + min(0, hits[0].neighbor)
    last = positions[-1][0] + max(0, hits[-1].neighbor)
    if first < 0 or last >= len(ids) or last - first >= 3:
        return []
    selected = ids[first:last + 1]
    if not all(cid in views and views[cid].text.strip() for cid in selected):
        return []
    for left, right in zip(selected, selected[1:]):
        end, start = views[left].end, views[right].start
        if type(end) is int and type(start) is int and not end <= start <= end + 1:
            return []
    if hits[0].neighbor < 0 and not _MATH.search(views[selected[0]].text[-240:]):
        return []
    if hits[-1].neighbor > 0 and _QUERY.match(views[selected[-1]].text.lstrip()):
        return []
    return selected


def reference_passages(query: str, index: VectorIndex, store: DocumentStore,
                       source_id: str | None = None) -> list[str]:
    """Return only unambiguous, indexed evidence from a single PDF, in source order."""
    request = _request(query)
    if not request:
        return []
    kind, labels = request
    if source_id is None:
        paper = match_pdf_title(query, store.source_filenames())
        if not paper and re.search(r"\.pdf\b", query, re.I):
            return []
        source_id = paper.source_id if paper else None
    pages = requested_pages(query)
    if pages:
        locations = {cid: (lo, hi) for cid, _, lo, hi in store.pdf_page_candidates(*pages, source_id)}
        allowed = locations.keys()
    else:
        allowed = store.pdf_chunk_ids(source_id) if source_id is not None else None
    ids = [cid for cid in index.chunk_ids if allowed is None or cid in allowed]
    if len(ids) > _MAX_ROWS:
        return []
    pattern = _statement(kind, labels)
    remaining = _MAX_CHARS
    found: dict[str, _Hit] = {}
    views = {}
    matched_source = None
    for offset in range(0, len(ids), 32):
        for chunk in store.get_chunks_by_ids(ids[offset:offset + 32]):
            if chunk.modality != "pdf" or (source_id is not None and chunk.source_id != source_id):
                continue
            remaining -= len(chunk.text)
            if remaining < 0:
                return []
            if pages:
                chunk = page_view(chunk, *locations[chunk.id], *pages)
                if chunk is None:
                    continue
            start = chunk.metadata.get("page_start", chunk.metadata.get("page_number"))
            views[chunk.id] = _Passage(chunk.text, start, chunk.metadata.get("page_end", start))
            heading = pdf_heading(chunk)
            text = heading + "\n" + chunk.text if pattern.match(heading) else chunk.text
            for label, hit in _matches(chunk.id, text, pattern, kind):
                if matched_source is not None and matched_source != chunk.source_id:
                    return []
                if label in found and found[label].cid != chunk.id:
                    return []
                matched_source = chunk.source_id
                found[label] = hit
    if matched_source is None or any(label not in found for label in labels):
        return []
    return _evidence([found[label] for label in labels], matched_source, store, views)
