"""Resolve explicit PDF section references without changing the cited text."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from backend.db.document_store import DocumentStore
from backend.retrieval.named_pdf import pdf_heading
from backend.schemas import Chunk

_NUMBER = r"\d{1,4}(?:\.\d{1,4}){0,4}(?!\w|\.\d)"
_LABEL = r"(?:\b(?:sub)?section\b|\bsec\.?|§)"
_REQUEST = re.compile(rf'(?:{_LABEL}\s*#?\s*|[“"‘](?=\d+\.\d+))(?P<number>{_NUMBER})', re.I)
_MAX_ROWS = 2048
_MAX_CHARS = 2_000_000


def _words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def _request(query: str) -> tuple[str, str] | None:
    markers = list(_REQUEST.finditer(query))
    if len(markers) != 1:
        return None
    marker = markers[0]
    tail = query[marker.end():]
    if re.match(r"\s*(?:and|or|to|through|[,–—-])\s*\d", tail, re.I):
        return None
    # An explicit title disambiguates repeated section numbers across papers.
    if marker[0][0] in '“"‘':
        tail = tail.lstrip(".:–—- ")
    else:
        prefix = re.match(r'\s*(?:[“"‘:–—]|(?:on|titled|called)\s+(?!page\b))', tail, re.I)
        if not prefix:
            return marker["number"], ""
        tail = tail[prefix.end():].lstrip('“"‘ ')
    title = re.split(r'[”"’?,;:\n.]', tail[:200], maxsplit=1)[0]
    return marker["number"], _words(title)


def _has_section(text: str, start: re.Pattern, title: str) -> bool:
    for match in start.finditer(unicodedata.normalize("NFKC", text)):
        heading = match["title"].strip()
        if not heading or not heading[0].isalpha() or re.search(r"\.{3,}\s*\d+\s*$", heading):
            continue
        # A line such as "Section 3.2 describes ..." is a cross-reference.
        if match["label"] and not title and heading[0].islower():
            continue
        if not title or (_words(heading) + " ").startswith(title + " "):
            return True
    return False


def section_in_passages(query: str, passages: Iterable[Chunk]) -> str | None:
    """Resolve the section only within the caller's already scoped passage views."""
    request = _request(unicodedata.normalize("NFKC", query))
    if not request:
        return None
    number, title = request
    # Match only the requested number so a standalone page number on the
    # preceding line cannot consume the actual heading as its title.
    start = re.compile(
        rf"^[ \t]*(?P<label>{_LABEL}[ \t]*)?{re.escape(number)}[.:–—-]?"
        r"(?:[ \t]*\r?\n[ \t]*|[ \t]+)(?P<title>[^\n]{1,200})",
        re.I | re.M,
    )
    remaining = _MAX_CHARS
    found = None
    for chunk in passages:
        remaining -= len(chunk.text)
        if remaining < 0:
            return None
        if _has_section(pdf_heading(chunk), start, title) or _has_section(chunk.text, start, title):
            if found is not None:
                return None
            found = chunk.id
    return found


def find_section(query: str, store: DocumentStore, indexed: list[str] | set[str], source_id: str | None = None) -> str | None:
    """Find a unique indexed section start, ignoring references in running prose."""
    if not indexed or (source_id is None and re.search(r"\.pdf\b", query, re.I)):
        return None

    def passages() -> Iterable[Chunk]:
        eligible = indexed if source_id is None else store.pdf_chunk_ids(source_id).intersection(indexed)
        if len(eligible) > _MAX_ROWS:
            return
        ids = sorted(eligible)
        for offset in range(0, len(ids), 32):
            for chunk in store.get_chunks_by_ids(ids[offset:offset + 32]):
                if chunk.modality == "pdf" and (source_id is None or chunk.source_id == source_id):
                    yield chunk

    return section_in_passages(query, passages())
