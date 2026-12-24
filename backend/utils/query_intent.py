"""Narrow, provider-free detection of explicit multi-document questions.

Public API:
    limit = multi_document_source_limit(question)
        0 for ordinary questions, 2 for explicit "both/two papers|documents|
        sources", up to MAX_DOCUMENT_SOURCES for broader explicit comparisons
        or summaries across several documents.

Every pattern is a bounded, non-nested regex over a length-capped question,
so matching stays linear. The intent never calls a provider.
"""

from __future__ import annotations

import re

MAX_DOCUMENT_SOURCES = 4
_MAX_QUESTION_CHARS = 2000

_CONTAINERS = r"(?:papers|documents|docs|articles|(?:pdf\s+)?files|readings|pdfs)"
_SINGULAR = r"(?:paper|document|doc|article|(?:pdf\s+)?file|reading|pdf)"
_DETERMINER = r"(?:of\s+)?(?:the\s+|these\s+|those\s+)?(?:\w+\s+)?"

# Documents are explicit containers; a comparison or summary cue is required.
_PAIR_RE = re.compile(r"\b(?:both|two|2|pair\s+of)\s+" + _DETERMINER + _CONTAINERS + r"\b")
_THREE_RE = re.compile(r"\b(?:three|3)\s+" + _DETERMINER + _CONTAINERS + r"\b")
_MANY_RE = re.compile(
    r"\b(?:these|those|the|all|several|multiple|four|4|selected|provided|uploaded|different|various|my)\s+"
    r"(?:\w+\s+)?" + _CONTAINERS + r"\b|\beach\s+" + _SINGULAR + r"\b"
)
# "sources" alone is ambiguous ("sources of noise"); require an explicit
# document quantifier and accept a citation cue as well.
_SOURCES_RE = re.compile(
    r"\b(both|two|2|three|3|four|4|these|those|provided|uploaded|selected|given)\s+"
    r"(?:(two|three|four|provided|uploaded|selected)\s+)?sources\b(?!\s+of\b)"
)
_COMPARE_RE = re.compile(
    r"\b(?:compar\w*|contrast\w*|differ\w*|distinguish\w*|versus|vs|trade-?offs?|similarit\w*"
    r"|in\s+common|summar\w*|overview|synthes\w*)\b"
)
_CITE_RE = re.compile(r"\bcit(?:e|es|ed|ing|ation|ations)\b")

_PAIR_WORDS = frozenset({"both", "two", "2"})
_THREE_WORDS = frozenset({"three", "3"})
_ALL_DOCUMENTS = re.compile(
    r"\b(?:(?:all(?:\s+of)?|each\s+of)\s+(?:(?:my|the|these|those|our|your|uploaded|provided|selected|\d+|"
    r"two|three|four|five|six|seven|eight|nine|ten)\s+){0,3}(?:" + _CONTAINERS + r"|sources(?!\s+of\b))"
    r"|(?:every|each)\s+(?:(?:uploaded|provided|selected)\s+)?(?:" + _SINGULAR + r"|source(?!\s+of\b)))\b"
)
_SEARCH_FILES = re.compile(
    r"\b(?:use|using|include|read|check|review|scan|consult|search|across|(?:look|go|search)\s+through|"
    r"(?:look|search)\s+in)\s+$"
)
_FILES_REPORT = re.compile(
    r"\s+(?:discuss(?:es)?|(?:say|report|mention|describe|show|recommend|conclude|suggest|explain|cover|agree)s?)\b"
)
_NEGATED = re.compile(
    r"(?:\b(?:not|never|without|avoid|skip|ignore|except|exclude)|n['’]t)\s+(?:\w+\s+){0,3}$"
)
_EXCEPTION = re.compile(r"(?:\s*,\s*|\s+)(?:except|excluding|other\s+than|apart\s+from)\b")


def _excludes_files(q: str, scope: re.Match[str]) -> bool:
    return bool(_NEGATED.search(q, 0, scope.start()) or _EXCEPTION.match(q, scope.end()))


def requests_all_documents(question: str | None) -> bool:
    """Recognize explicit requests to search or discuss the whole collection."""
    q = (question or "")[:_MAX_QUESTION_CHARS].lower()
    scope = _ALL_DOCUMENTS.search(q)
    if not scope or _excludes_files(q, scope):
        return False
    return bool(_COMPARE_RE.search(q) or _CITE_RE.search(q)
                or _SEARCH_FILES.search(q, 0, scope.start()) or _FILES_REPORT.match(q, scope.end()))


def all_documents(question: str | None, config: dict) -> bool:
    ranking = config.get("pdf_ranking", "auto")
    return ranking == "all" or (ranking == "auto" and requests_all_documents(question))


def multi_document_source_limit(question: str | None) -> int:
    """Return how many distinct documents an explicit comparison asks for."""
    if not question:
        return 0
    q = question[:_MAX_QUESTION_CHARS].lower()
    compare = _COMPARE_RE.search(q)
    cue = compare or _CITE_RE.search(q)
    if not cue or _NEGATED.search(q, 0, cue.start()):
        return 0
    scope = _ALL_DOCUMENTS.search(q)
    if scope and _excludes_files(q, scope):
        return 0
    if compare:
        if _PAIR_RE.search(q):
            return 2
        if _THREE_RE.search(q):
            return 3
        if _MANY_RE.search(q):
            return MAX_DOCUMENT_SOURCES
    match = _SOURCES_RE.search(q)
    if match:
        words = {match.group(1), match.group(2)}
        if words & _PAIR_WORDS:
            return 2
        if words & _THREE_WORDS:
            return 3
        return MAX_DOCUMENT_SOURCES
    return 0


_FIGURE = re.compile(
    r"\b(?:diagrams?|figures?(?!\s+out\b)|charts?|plots?|pictures?|screenshots?|photos?|photographs?|"
    r"montages?|visibly|dashed lines?|bar heights?|"
    r"horizontal axis|vertical axis|x-axis|y-axis|legend)\b|\b(?:this|that|the) image\b|"
    r"\b(?:shown|pictured|depicted) (?:on|in) (?:the )?slide\b",
    re.IGNORECASE,
)


_VISUAL_REFERENCE = re.compile(r"\b(?:slides?|samples?|renderings?|foreground|background|(?:left|right)-hand)\b", re.I)
_APPEARANCE = re.compile(r"\b(?:which|what)\b[^?.!]{0,100}\b(?:colou?rs?|lettering|patterns?|looks? like)\b"
                         r"|\bwhich (?:material|surface|texture) (?:looks?|appears?|forms?|has)\b", re.I)


_PANEL = re.compile(r"\bpanels?\b", re.I)
_PANEL_MEASUREMENT = re.compile(
    r"\b(?:mass(?:es)?|weights?|weigh(?:s|ed|ing)?|lengths?|widths?|thickness(?:es)?|areas?|"
    r"grams?|kilograms?|millimeters?|centimeters?|metres?|meters?|kg|mm|cm)\b", re.I
)
_CALCULATION = re.compile(
    r"\b(?:calculate|compute|sum|total|mean|average|product|ratio|difference|normaliz\w*|normalis\w*)\b", re.I
)
_QUANTITY = re.compile(r"(?<!\w)[+−-]?(?:\d+(?:[.,]\d+)?|[.]\d+)")
_PANEL_VISUAL = re.compile(
    r"\b(?:shown|printed|displayed|depicted|visible|illustrated|legend|"
    r"read|inspect|describe|identify|colou?rs?|patterns?|textures?|left[- ]hand|right[- ]hand)\b"
    r"|\blabell?ed\s+(?:on|in)\b|\b(?:left|right|upper|lower|top|bottom)\s+panels?\b"
    r"|\bwhich\s+(?:one|panels?|of\s+(?:the|these)\s+panels?)\b", re.I
)


def is_figure_question(question: str) -> bool:
    if _FIGURE.search(question) or (_VISUAL_REFERENCE.search(question) and _APPEARANCE.search(question)):
        return True
    if not _PANEL.search(question):
        return False
    # A physical panel with given measurements also occurs in self-contained arithmetic problems.
    given_measurements = (_CALCULATION.search(question) and _PANEL_MEASUREMENT.search(question)
                          and len(_QUANTITY.findall(question)) >= 2)
    return not given_measurements or bool(_PANEL_VISUAL.search(question))
