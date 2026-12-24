"""Resolve unambiguous names and balance searches across the requested PDFs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

from backend.retrieval.named_pdf import OTHER_FILE, NamedPDF, literal_pdfs, match_pdf_title, pdf_title
from backend.retrieval.pdf_keywords import STOP_WORDS
from backend.utils.query_intent import MAX_DOCUMENT_SOURCES, all_documents

_COMPARE = re.compile(
    r"\b(?:compar(?:e[ds]?|ing|isons?)|contrast\w*|differ(?:s|ed|ing|ences?|ent)?"
    r"|distinguish\w*|versus|vs|similarit\w*|in common)\b", re.I,
)
_ALL = re.compile(
    r"\b(?:all|every)\s+(?:(?:of|my|the|these|those|provided|uploaded|two|three|four|five|six|seven|"
    r"eight|nine|ten|\d+)\s+){0,3}(?:papers?|documents?|files?|pdfs?|sources?)\b", re.I,
)
_EXCLUSION = re.compile(
    r"\b(?:except(?: for)?|excluding|exclude|ignore|skip|without(?: using)?|other than|apart from|"
    r"instead of|not(?: using| use| from| including)?|don['’]t use)\s+", re.I,
)
_GENERIC = frozenset("compare contrast differences both paper papers each original pdf".split())


@dataclass(frozen=True)
class PDFComparison:
    sources: tuple[str, ...]
    focus: str


def _with_exclusions(query: str, config: dict, filenames: dict[str, str]) -> dict | None:
    """An excluded filename must never become the target of a positive lookup."""
    for marker in _EXCLUSION.finditer(query):
        before, after = query[:marker.start()], query[marker.end():]
        excluded = literal_pdfs(after, filenames)
        if excluded is None:
            continue
        if excluded:
            # Distinguish "not X.pdf" from "not mentioned in X.pdf".
            start = after.casefold().find(filenames[excluded[0]].casefold())
            if after[:start].strip(" \t\"'‘“«`").casefold() not in {"", "the", "file", "the file"}:
                continue
        included = literal_pdfs(before, filenames)
        if included is None and _ALL.search(before) and excluded:
            included = tuple(source for source in filenames if source not in excluded)
        if (not included or not excluded or set(included).intersection(excluded)
                or len(included) > MAX_DOCUMENT_SOURCES):
            return {**config, "pdf_unresolved": True}
        if len(included) == 1:
            return {**config, "pdf_paper": NamedPDF(included[0], set())}
        comparison = PDFComparison(included, before)
        names = {sid: filenames[sid] for sid in included} if ".pdf" in before.casefold() else {}
        return {**config, "pdf_comparison": comparison, "pdf_names": names}
    return None


def resolve_pdf_scope(query: str, config: dict, filenames: dict[str, str]) -> dict:
    """Bind file identity before any rewriting, independently of the ranking policy."""
    if OTHER_FILE.search(query):
        # Never infer PDF titles from the stems of other explicitly named files.
        return config
    if ".pdf" in query.casefold() and (scope := _with_exclusions(query, config, filenames)):
        return scope
    if config.get("pdf_ranking") == "all" or (_ALL.search(query) and all_documents(query, config)):
        return {**config, "pdf_ranking": "all"}
    literals = literal_pdfs(query, filenames)
    if literals is not None and not 1 <= len(literals) <= MAX_DOCUMENT_SOURCES:
        return {**config, "pdf_unresolved": True}
    comparison = None
    if literals and len(literals) > 1:
        focus = query.casefold()
        for name in sorted((filenames[s] for s in literals), key=len, reverse=True):
            focus = focus.replace(name.casefold(), " ")
        comparison = PDFComparison(literals, _focus(re.findall(r"[^\W_]+", focus), query))
    elif not literals and not re.search(r"\b(?:slides?|presentation)\b", query, re.I):
        comparison = named_comparison(query, filenames)
    if comparison and not literals and not _COMPARE.search(query):
        # "In X, what speedup over Y was reported?" asks for the claim made by X.
        prefix = re.match(r"^\s*(?:in|according to)\s+([^,?]+),", query, re.I)
        if prefix and (paper := match_pdf_title(prefix[0], filenames)):
            return {**config, "pdf_paper": paper}
    if comparison:
        names = {sid: filenames[sid] for sid in comparison.sources}
        return {**config, "pdf_comparison": comparison, "pdf_names": names}
    if all_documents(query, config):
        return {**config, "pdf_ranking": "all"}
    if paper := match_pdf_title(query, filenames):
        return {**config, "pdf_paper": paper}
    return config


def _focus(terms: list[str], fallback: str) -> str:
    focus = " ".join(w for w in terms if w not in STOP_WORDS and w not in _GENERIC)
    return focus if len(focus) >= 4 else fallback


def named_comparison(query: str, filenames: dict[str, str]) -> PDFComparison | None:
    """Resolve disjoint titles. Initials require uppercase and an unambiguous match."""
    explicit = _COMPARE.search(query)
    words = re.findall(r"[^\W_]+", query)
    normalized = [w.casefold() for w in words]
    positions = defaultdict(list)
    for index, word in enumerate(normalized):
        positions[word].append(index)
    spans: dict[tuple[int, int], set[str]] = defaultdict(set)
    for source, name in filenames.items():
        if not name.lower().endswith(".pdf"):
            continue
        title = pdf_title(name).split()
        if not title:
            continue
        for start in positions.get(title[0], ()):
            stop = start + len(title)
            if normalized[start:stop] != title:
                continue
            if len(title) == 1 and (len(title[0]) < 3 or (not explicit and words[start].islower())):
                continue
            spans[start, stop].add(source)
        if 3 <= len(title) <= 8:
            initials = "".join(w[0] for w in title)
            for start in positions.get(initials, ()):
                if words[start].isupper():
                    spans[start, start + 1].add(source)

    selected: dict[str, None] = {}
    end = 0
    terms = []
    for start, stop in sorted(spans, key=lambda span: (span[0], -span[1])):
        if start < end:
            continue
        sources = spans[start, stop]
        if len(sources) != 1:
            return None
        selected[next(iter(sources))] = None
        terms.extend(normalized[end:start])
        end = stop
    if not 2 <= len(selected) <= MAX_DOCUMENT_SOURCES:
        return None
    # The files are already scoped. Searching their titles again rewards title
    # pages and references to the other work over text about the actual question.
    terms.extend(normalized[end:])
    return PDFComparison(tuple(selected), _focus(terms, query))
