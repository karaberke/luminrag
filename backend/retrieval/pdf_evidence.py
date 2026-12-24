"""Recover definitions that answer a question in different words from its introduction."""

from __future__ import annotations

from collections import Counter
import re
from typing import TYPE_CHECKING

from backend.retrieval.pdf_keywords import STOP_WORDS
from backend.schemas import Chunk

if TYPE_CHECKING:
    from backend.db.document_store import DocumentStore
    from backend.retrieval.vector_retriever import VectorIndex


_EXPLANATION = re.compile(r"\b(?:explain|define|definition|describe|understand|strategy|what (?:is|are)|how (?:do|does))\b", re.I)
_GENERIC = frozenset("explain define definition describe understand strategy model method approach paper section".split())
_INTRODUCTION = re.compile(
    r"\b(?:let \w+ be (?:an? |the )?|we (?:define|call|introduce) |definition (?:\d+ )?)"
    r"((?:\w+ ){0,6}\w+)|\b(\w+) (?:is|are) (?:defined|called|an?\b)",
)


def _terms(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.casefold())


def _definition_score(text: str, terms: set[str]) -> int:
    words = _terms(text)
    counts = Counter(words)
    # Prefer an introduction that continues to discuss the concept over a passing mention.
    return max((counts[word] for match in _INTRODUCTION.finditer(" ".join(words))
                for word in (match[1] or match[2]).split() if word in terms), default=0)


def supporting_passages(query: str, index: VectorIndex, store: DocumentStore, dense: list[str],
                        source_id: str | None) -> dict[str, str]:
    """One scoped follow-up per leading paper. Keep real chunk IDs for filtering and citations."""
    if section := index.pdf_section(store, query, source_id):
        return {section: "section"}
    if not _EXPLANATION.search(query):
        return {}
    terms = {w for w in _terms(query) if len(w) >= 4 and w not in STOP_WORDS and w not in _GENERIC}
    if not terms:
        return {}
    # Search for the subject independently of qualifiers that may occur only in the abstract.
    focus = re.findall(r"\b(\w+)\s+(?:model|method|algorithm|mechanism|framework)\b", query.casefold())
    subject = terms.intersection(focus) or terms
    seen = set()
    for lead in store.get_chunks_by_ids(dense[:3]):
        if lead.modality != "pdf" or lead.source_id in seen:
            continue
        if len(terms.intersection(_terms(lead.text))) < min(2, len(terms)):
            continue
        seen.add(lead.source_id)
        ids = index.pdf_keyword_ids(store, " ".join(sorted(subject)), 36, lead.source_id)
        candidates = store.get_chunks_by_ids(ids)
        score, definition = max(((_definition_score(c.text, subject), c) for c in candidates),
                                default=(0, None), key=lambda item: item[0])
        if score and definition:
            return {lead.id: "overview", definition.id: "definition"}
        if len(seen) == 2:
            break
    return {}


def prioritize_passages(ranked: list[tuple[Chunk, float]],
                        retrieved: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
    """Preserve explicit locations and a bounded amount of complementary evidence after filtering."""
    # The original question precedes its subquestions, which often drop a qualifier.
    selected = {}
    for chunk, _ in retrieved:
        role = getattr(chunk, "pdf_match", None)
        if role in {"section", "definition", "overview"}:
            selected.setdefault(role, chunk.id)
    if not selected:
        return ranked
    priority = [selected.get("section"), ranked[0][0].id, selected.get("definition"), selected.get("overview")]
    order = {cid: i for i, cid in enumerate(dict.fromkeys(priority))}
    return sorted(ranked, key=lambda item: order.get(item[0].id, len(order)))
