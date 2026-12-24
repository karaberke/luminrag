"""Keep exact phrases from a named PDF in the bounded set of evidence candidates."""

from collections.abc import Iterable
from dataclasses import dataclass
import re

from backend.schemas import Chunk
from backend.utils.query_intent import multi_document_source_limit


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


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
    if not filenames or multi_document_source_limit(query) or re.search(r"\b(?:slides?|pptx|presentation)\b", query, re.I):
        return None
    question = f" {_normalize(query)} "
    matches = []
    for source, filename in filenames.items():
        stem = re.sub(r"^\d+(?:\.\d+)?\s*[-_]\s*", "", filename.rsplit(".", 1)[0])
        title = _normalize(stem)
        if " " not in title:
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
