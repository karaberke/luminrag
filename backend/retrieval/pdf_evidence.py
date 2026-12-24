"""Recover definitions that answer a question in different words from its introduction."""

from __future__ import annotations

from collections import Counter
import re
import unicodedata
from typing import TYPE_CHECKING

from backend.retrieval.pdf_keywords import STOP_WORDS
from backend.retrieval.pdf_references import reference_passages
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


_METHOD = re.compile(r"\b(strategy|approach|technique|method|(?:main|key) idea)\b", re.I)
_METHOD_STATEMENT = re.compile(
    r"\b(?:our|the|a) (?:main |key |basic )?(strategy|approach|technique|method|idea) (?:is|was|consists)\b"
)


def _method_passages(query: str, index: VectorIndex, store: DocumentStore, source: str,
                     terms: set[str]) -> list[str]:
    """Pair an explicit method statement with the nearby goal it applies to."""
    request = _METHOD.search(query)
    if not request or len(terms) < 2:
        return []
    target = request[1].casefold().split()[-1]
    candidates = set(index.pdf_keyword_ids(store, target, 12, source))
    if not candidates:
        return []
    rows = store.pdf_passage_texts(source)
    matches = []
    for pos, (cid, text) in enumerate(rows):
        if cid not in candidates:
            continue
        normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        if not any(m[1] == target for m in _METHOD_STATEMENT.finditer(normalized)):
            continue
        if len(terms.intersection(_terms(normalized))) >= 2:
            matches.append([cid])
        elif pos:
            prev, intro = rows[pos - 1]
            if prev in index.chunk_ids and len(terms.intersection(_terms(intro))) >= 2:
                matches.append([prev, cid])
    return matches[0] if len(matches) == 1 else []


def _term_source(definition: Chunk, terms: set[str], index: VectorIndex, store: DocumentStore) -> str | None:
    """Look for a repeated acronym's explicit expansion in the same document."""
    counts = Counter(re.findall(r"\b[A-Z]{3,8}\b", definition.text))
    names = [name for name, n in counts.most_common(3) if n > 1]
    if not names:
        return None
    ids = index.pdf_keyword_ids(store, " ".join(names), 36, definition.source_id)
    expansions = {}
    for chunk in store.get_chunks_by_ids(ids):
        for match in re.finditer(r"\(\s*([A-Z]{3,8})\s*\)", chunk.text):
            name = match[1]
            if name not in names:
                continue
            words = _terms(chunk.text[max(0, match.start() - 160):match.start()])[-len(name):]
            if "".join(w[0] for w in words) != name.lower():
                continue
            if name.lower() in terms or terms.intersection(words):
                expansions.setdefault(tuple(words), chunk.id)
    return next(iter(expansions.values())) if len(expansions) == 1 else None


def supporting_passages(query: str, index: VectorIndex, store: DocumentStore, dense: list[str],
                        source_id: str | None) -> dict[str, str]:
    """Reserve supporting evidence from a single paper, keeping original IDs for citations."""
    if ids := reference_passages(query, index, store, source_id):
        return dict.fromkeys(ids, "reference")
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
            matches = {lead.id: "overview", definition.id: "definition"}
            if term := _term_source(definition, terms, index, store):
                matches.setdefault(term, "term")
            for cid in _method_passages(query, index, store, lead.source_id, terms):
                matches.setdefault(cid, "method")
            return matches
        if len(seen) == 2:
            break
    return {}


def prioritize_passages(ranked: list[tuple[Chunk, float]],
                        retrieved: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
    """Preserve explicit locations and a bounded amount of complementary evidence after filtering."""
    # The original question precedes its subquestions, which often drop a qualifier.
    selected = {}
    references = []
    methods = []
    for chunk, _ in retrieved:
        role = getattr(chunk, "pdf_match", None)
        if role == "reference":
            references.append(chunk.id)
        elif role == "method":
            methods.append(chunk.id)
        elif role in {"section", "definition", "overview", "term"}:
            selected.setdefault(role, chunk.id)
    if not selected and not references:
        return ranked
    priority = [*references, selected.get("section"), ranked[0][0].id, selected.get("definition"),
                selected.get("overview"), selected.get("term"), *methods[:2]]
    order = {cid: i for i, cid in enumerate(dict.fromkeys(priority))}
    return sorted(ranked, key=lambda item: order.get(item[0].id, len(order)))
