"""Keep exact phrases from a named PDF in the bounded set of evidence candidates."""

from collections.abc import Iterable
from dataclasses import dataclass
import re

from backend.schemas import Chunk
from backend.utils.query_intent import multi_document_source_limit

_PDF_SUFFIX = re.compile(r"(?<=\S)\.pdf\b", re.I)
OTHER_FILE = re.compile(r"\.(?:pptx?|docx?|xlsx?|epub|txt|md|html?|csv|png|webp|jpe?g)\b", re.I)
_OPEN_QUOTE = {'"': '"', "'": "'", "”": "“", "’": "‘", "`": "`", "»": "«"}
# An unquoted name can contain spaces. Only accept a suffix following a
# clear question or list boundary, so "of Revised Notes.pdf" cannot silently
# select a different upload named "Notes.pdf".
_FILE_LEAD = re.compile(
    r"\b(?:in|from|of|for|to|by|on|at|about|within|between|against|with|and|or|versus|vs\.?"
    r"|compare|contrast|summari[sz]e|explain|describe|read|use|using|see|cite|review|check|search"
    r"|how|what|whether|does|did|do|is|are|was|were|can|could|would|has|have|had|says?|mentions?"
    r"|include|including|excluding|except|not|both|only"
    r"|the|my|uploaded|attached|paper|file|document|pdf|named|called|titled)$"
)


def single_pdf_reference(query: str) -> bool:
    return len(_PDF_SUFFIX.findall(query)) == 1


def _filename_boundary(text: str, start: int, end: int) -> bool:
    before = text[:start]
    after = text[end:end + 1]
    if after in _OPEN_QUOTE and text[end:end + 2] not in {"'s", "’s"}:
        return before.endswith(_OPEN_QUOTE[after])
    lead = before.rstrip()
    if not lead or lead[-1] in "([{,:;!?&\"'“‘«`":
        return True
    return before[-1].isspace() and bool(_FILE_LEAD.search(lead))


def literal_pdfs(query: str, filenames: dict[str, str]) -> tuple[str, ...] | None:
    """Return distinct source IDs in mention order, () on any miss, or None without a literal."""
    text = query.casefold()
    if not _PDF_SUFFIX.search(text):
        return None
    by_name: dict[str, str | None] = {}
    for source, filename in filenames.items():
        name = filename.casefold()
        if name.endswith(".pdf"):
            by_name[name] = source if name not in by_name else None

    sources: dict[str, None] = {}
    previous = 0
    for suffix in _PDF_SUFFIX.finditer(text):
        end = suffix.end()
        name = max((n for n in by_name if text.endswith(n, previous, end)), key=len, default=None)
        if not name or not _filename_boundary(text, end - len(name), end):
            return ()
        source = by_name[name]
        if source is None:
            return ()
        sources[source] = None
        previous = end
    return tuple(sources)


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def pdf_title(filename: str) -> str:
    stem = re.sub(r"^\d+(?:\.\d+)?\s*[-_]\s*", "", filename.rsplit(".", 1)[0])
    return _normalize(stem)


def _phrases(text: str) -> set[tuple[str, str]]:
    words = text.split()
    return {(a, b) for a, b in zip(words, words[1:]) if len(a) >= 4 and len(b) >= 4}


def pdf_heading(chunk: Chunk) -> str:
    """Use a local heading as context, separate from the quoted passage and its offsets."""
    title = chunk.metadata.get("section_title")
    page = chunk.metadata.get("section_title_page")
    if not isinstance(title, str) or page is None or page != chunk.metadata.get("page_start") or chunk.modality != "pdf":
        return ""
    return " ".join(title[:200].split())


def matching_heading(query: str, headings: Iterable[tuple[str, str]], indexed: set[str]) -> str | None:
    """Find a section named in the question even when the body uses only pronouns."""
    phrases = _phrases(_normalize(query))
    if not phrases:
        return None
    best, match = 0, None
    for chunk_id, heading in headings:
        if chunk_id not in indexed:
            continue
        overlap = len(phrases & _phrases(_normalize(heading)))
        if overlap > best:
            best, match = overlap, chunk_id
    return match


@dataclass(frozen=True)
class NamedPDF:
    source_id: str
    phrases: set[tuple[str, str]]

    def overlap(self, text: str) -> int:
        return len(self.phrases & _phrases(_normalize(text)))


def named_pdf(query: str, chunks: Iterable[Chunk]) -> NamedPDF | None:
    return match_pdf_title(query, {
        chunk.source_id: chunk.metadata["original_filename"]
        for chunk in chunks
        if isinstance(chunk.metadata.get("original_filename"), str)
    })


def match_pdf_title(query: str, filenames: dict[str, str]) -> NamedPDF | None:
    """Resolve overlapping titles as one mention, but leave comparisons unscoped."""
    if not filenames or multi_document_source_limit(query):
        return None
    sources = literal_pdfs(query, filenames)
    if sources is not None:
        if len(sources) != 1:
            return None
        source = sources[0]
        parts = query.casefold().split(filenames[source].casefold())
        return NamedPDF(source, {pair for part in parts for pair in _phrases(_normalize(part))})
    if OTHER_FILE.search(query) or re.search(r"\b(?:slides?|pptx|presentation)\b", query, re.I):
        return None

    question = f" {_normalize(query)} "
    matches = []
    for source, filename in filenames.items():
        title = pdf_title(filename)
        if " " not in title and not (len(title) >= 3 and re.match(
                rf"^ (?:in|according to) (?:the (?:paper )?)?{re.escape(title)} ", question)):
            continue
        start = question.find(f" {title} ")
        while start != -1:
            end = start + len(title) + 1
            matches.append((start, end, source))
            start = question.find(f" {title} ", end)
    if not matches:
        return None

    # An abbreviated filename may match the start of a longer title, while
    # another paper matches its suffix ("Improved Denoising Diffusion …").
    first, last, source = min(matches, key=lambda m: (m[0], -m[1]))
    if not filenames[source].lower().endswith(".pdf"):
        return None
    # Do not turn an unavailable "In Improved X, ..." into a request for X.
    target = re.match(r"^\s*(?:in|according to)\s+([^,?]+),", query, re.I)
    if target and first < len(_normalize(target[0])) and question[:first].strip() not in {
        "in", "in the", "in the paper", "according to", "according to the", "according to the paper",
    }:
        return None
    for start, end, other in matches:
        if other == source:
            continue
        if (first, last) == (start, end) or start >= last:
            return None
    terms = _phrases(question[:first]) | _phrases(question[last:])
    return NamedPDF(source, terms)
