"""
Stage 4.1 - Dense Retrieval: vector_retriever.py

Builds and queries a NumPy vector index over ingested Chunks.
Uses IndexFlatIP (inner product = cosine on L2-normalised vectors).

VectorIndex lifecycle:
    index = VectorIndex(embedder)
    index.build(chunks)           # embed all chunks and populate NumPy
    index.save(path)              # persist index + chunk-ID sidecar
    index = VectorIndex(embedder)
    index.load(path)              # restore from disk
    hits = index.search(query)   # [(chunk_id, score), ...]

Public retrieval function:
    result = retrieve_dense(query, index, store, config)
    # -> RetrievalResult(chunks=[...], subgraph=[], routing_mode="dense")
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re

import numpy as np

from backend.db.document_store import DocumentStore
from backend.credentials import is_hosted
from backend.native import top_k_rows
from backend.retrieval.embedder import PINNED_EMBEDDING_MODELS, Embedder, query_embedding
from backend.retrieval.named_pdf import NamedPDF, match_pdf_title, matching_heading, single_pdf_reference
from backend.retrieval.fusion import fuse_rankings, interleave
from backend.retrieval.pdf_comparison import PDFComparison
from backend.retrieval.pdf_evidence import supporting_passages
from backend.retrieval.pdf_keywords import keyword_expression
from backend.retrieval.pdf_pages import has_page_request, located_pdf_pages
from backend.retrieval.pdf_references import reference_passages
from backend.retrieval.pdf_sections import find_section
from backend.retrieval.slide_context import use_slide_context
from backend.schemas import Chunk, RetrievalResult
from backend.utils.query_intent import all_documents, is_figure_question, multi_document_source_limit

logger = logging.getLogger(__name__)


class IndexModelMismatchError(ValueError):
    """Stored vectors need rebuilding with the currently configured model."""


class StoredEmbeddingModelChanged(IndexModelMismatchError):
    """A validated index was built with a different supported embedding model."""

    def __init__(self, model: str, chunk_ids: list[str]) -> None:
        super().__init__(f"Vector index has a different embedding model ({model}).")
        self.chunk_ids = chunk_ids


class VectorIndex:
    """Exact cosine retrieval over a compact float32 matrix, with no DB server."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._index: np.ndarray | None = None
        self._chunk_ids: list[str] = []
        self._model_name: str | None = None
        self._presentation_rows: dict[str, int] = {}

    def _record_presentation_rows(self, chunks: list[Chunk], start: int) -> None:
        # Exact string references to freshly encoded passages, local to this
        # index. Old on-disk indices can always fall back to ordinary embedding.
        for row, chunk in enumerate(chunks, start):
            if chunk.is_presentation_slide and not chunk.hidden_picture:
                self._presentation_rows[chunk.text] = row

    def copy_presentation_vector(self, text: str, embedder: Embedder) -> np.ndarray | None:
        if (embedder is not self._embedder or self._model_name != getattr(embedder, "model_name", None)
                or self._index is None):
            return None
        row = self._presentation_rows.get(text)
        if row is None:
            return None
        vector = self._index[row].copy()
        vector.flags.writeable = False
        return vector

    @property
    def embeddings(self) -> np.ndarray:
        if self._index is None:
            return np.empty((0, self._embedder.dimension), dtype=np.float32)
        return self._index.copy()

    @property
    def chunk_ids(self) -> list[str]:
        return list(self._chunk_ids)

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    @property
    def model_name(self) -> str | None:
        return self._model_name or getattr(self._embedder, "model_name", None)

    def build(self, chunks: list[Chunk], *, reuse_from: VectorIndex | None = None,
              previous_chunks: list[Chunk] | None = None) -> None:
        if not chunks:
            raise ValueError("Cannot build an index from an empty chunk list.")
        chunk_ids = [chunk.id for chunk in chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Chunk IDs must be unique within an index.")
        dim = self._embedder.dimension
        model_name = getattr(self._embedder, "model_name", None)
        previous_rows: dict[str, tuple[str, int]] = {}
        row_by_text: dict[str, int] = {}
        if (reuse_from is not None and reuse_from._embedder is self._embedder
                and reuse_from._index is not None and reuse_from._index.shape[1] == dim
                and reuse_from._model_name == model_name and previous_chunks is not None):
            positions = {cid: i for i, cid in enumerate(reuse_from._chunk_ids)}
            for old_chunk in previous_chunks:
                position = positions.get(old_chunk.id)
                if position is not None:
                    previous_rows[old_chunk.id] = (old_chunk.text, position)
                    row_by_text.setdefault(old_chunk.text, position)

        embeddings = np.empty((len(chunks), dim), dtype=np.float32)
        pending: dict[str, list[int]] = {}
        for i, chunk in enumerate(chunks):
            previous = previous_rows.get(chunk.id)
            # Keep each unchanged row exactly. Moving a passage or sharing its
            # text with another source also permits reuse within this index.
            row = previous[1] if previous and previous[0] == chunk.text else row_by_text.get(chunk.text)
            if row is None:
                pending.setdefault(chunk.text, []).append(i)
            else:
                embeddings[i] = reuse_from._index[row]
        if pending:
            vectors = self._embedder.embed(list(pending))
            if vectors.shape != (len(pending), dim) or not np.isfinite(vectors).all():
                raise ValueError("Embedding dimensions do not match the configured model.")
            for vector, destination_rows in zip(vectors, pending.values()):
                for row in destination_rows:
                    embeddings[row] = vector
        self._index = np.ascontiguousarray(embeddings, dtype=np.float32)
        self._chunk_ids = chunk_ids
        self._model_name = model_name
        self._presentation_rows = {}
        self._record_presentation_rows(chunks, 0)
        logger.info("NumPy index built: %d vectors, dim=%d", len(chunks), dim)

    def add(self, chunks: list[Chunk]) -> None:
        """Append new chunks; duplicate IDs require a complete replacement build."""
        if not chunks:
            return
        ids = [chunk.id for chunk in chunks]
        if len(set(ids)) != len(ids) or set(ids).intersection(self._chunk_ids):
            raise ValueError("Chunk IDs must be unique within an index.")
        vectors = self._embedder.embed([chunk.text for chunk in chunks])
        if vectors.shape != (len(chunks), self._embedder.dimension) or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding matrix.")
        self._index = np.ascontiguousarray(vectors if self._index is None else np.concatenate([self._index, vectors]), dtype=np.float32)
        self._record_presentation_rows(chunks, len(self._chunk_ids))
        self._chunk_ids = self._chunk_ids + ids
        self._model_name = getattr(self._embedder, "model_name", None)

    def save(self, index_path: str | Path) -> None:
        if self._index is None:
            raise RuntimeError("Index has not been built yet.")
        index_path = Path(index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        # A file handle prevents NumPy from appending another suffix to old paths.
        with index_path.open("wb") as stream:
            np.save(stream, self._index, allow_pickle=False)
        index_path.with_suffix(".json").write_text(json.dumps({
            "version": 1, "model": self._model_name, "chunk_ids": self._chunk_ids,
        }), encoding="utf-8")

    def load(self, index_path: str | Path) -> None:
        index_path = Path(index_path)
        if not index_path.exists():
            raise FileNotFoundError(f"Vector index not found: {index_path}")
        try:
            with index_path.open("rb") as stream:
                version = np.lib.format.read_magic(stream)
                if version not in {(1, 0), (2, 0)}:
                    raise ValueError("Unsupported NumPy version.")
                read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, _fortran_order, dtype = read_header(stream, max_header_size=4096)
                row_limit = 20000 if is_hosted() else 100000
                if (len(shape) != 2 or shape[0] > row_limit or dtype != np.dtype("float32")
                        or shape[1] != self._embedder.dimension):
                    raise IndexModelMismatchError("Vector index dimensions or format are incompatible with the configured embedding model.")
                # Reject declared giant arrays or truncated payloads before
                # np.load can allocate memory from an untrusted bundle header.
                if index_path.stat().st_size != stream.tell() + shape[0] * shape[1] * dtype.itemsize:
                    raise ValueError("NumPy vector payload length does not match its header.")
                stream.seek(0)
                candidate = np.load(stream, allow_pickle=False)
        except (ValueError, OSError, EOFError):
            raise IndexModelMismatchError("Vector index is incompatible; rebuild from stored documents.") from None
        if not isinstance(candidate, np.ndarray) or candidate.ndim != 2 or candidate.dtype != np.float32 or not np.isfinite(candidate).all():
            raise ValueError("Vector index is incompatible with the configured embedding model.")
        if candidate.shape[1] != self._embedder.dimension:
            raise IndexModelMismatchError("Vector index dimensions are incompatible with the configured embedding model.")
        metadata = json.loads(index_path.with_suffix(".json").read_text(encoding="utf-8"))
        legacy = isinstance(metadata, list)
        if not legacy:
            version = metadata.get("version") if isinstance(metadata, dict) else None
            if type(version) is not int or version != 1:
                raise ValueError("Unsupported vector index sidecar format.")
        chunk_ids = metadata if legacy else metadata.get("chunk_ids")
        if (not isinstance(chunk_ids, list) or not all(isinstance(cid, str) and cid for cid in chunk_ids)
                or len(set(chunk_ids)) != len(chunk_ids) or len(chunk_ids) != len(candidate)):
            raise ValueError("Vector index and chunk-ID sidecar do not match.")
        model_name = getattr(self._embedder, "model_name", None)
        previous_model = None if legacy else metadata.get("model")
        if chunk_ids and (not model_name or previous_model != model_name):
            if previous_model in PINNED_EMBEDDING_MODELS and model_name in PINNED_EMBEDDING_MODELS:
                raise StoredEmbeddingModelChanged(previous_model, chunk_ids)
            raise IndexModelMismatchError("Vector index sidecar has an unknown or different embedding model; rebuild from stored documents.")
        self._index = np.ascontiguousarray(candidate)
        self._chunk_ids = chunk_ids
        self._model_name = model_name
        self._presentation_rows = {}

    def search(self, query: str, top_k: int = 5, *, query_vector: np.ndarray | None = None,
               allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        if self._index is None:
            raise RuntimeError("Index has not been built or loaded.")
        k = min(top_k, len(self._chunk_ids))
        if k <= 0:
            return []
        if query_vector is None:
            query_vector = query_embedding(self._embedder, query)
        query_vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query_vector.shape != (self._index.shape[1],) or not np.isfinite(query_vector).all():
            raise ValueError("Invalid query embedding.")
        scores = self._index @ query_vector
        if allowed_ids is None:
            positions = top_k_rows(scores, k)
        else:
            rows = np.fromiter((i for i, cid in enumerate(self._chunk_ids) if cid in allowed_ids), dtype=np.intp)
            positions = rows[top_k_rows(scores[rows], min(k, len(rows)))]
        return [(self._chunk_ids[i], float(scores[i])) for i in positions]

    def presentation_keyword_ids(self, store: DocumentStore, expression: str) -> list[str]:
        # build(), add(), and load() replace this list when index membership changes.
        return store.presentation_keyword_ids(self._chunk_ids, expression, _KEYWORD_CANDIDATES)

    def pdf_keyword_ids(self, store: DocumentStore, query: str, limit: int, source_id: str | None) -> list[str]:
        return store.pdf_keyword_ids(self._chunk_ids, query, limit, source_id)

    def pdf_section(self, store: DocumentStore, query: str, source_id: str | None) -> str | None:
        return find_section(query, store, self._chunk_ids, source_id)

    def correct_pdf_query(self, store: DocumentStore, query: str) -> str:
        return store.correct_pdf_query(self._chunk_ids, query)

    def add_complementary_slides(self, query: str, store: DocumentStore, chunks: list[Chunk]) -> list[Chunk]:
        # Reserve two of the existing twelve cross-encoder candidates. Translation, OCR and
        # notes remain the original indexed passages, with their original citation identifiers.
        keep = chunks[:-2]
        excluded = {(c.source_id, c.metadata["slide_number"]) for c in keep}
        ids = store.complementary_slide_ids(self._chunk_ids, query, excluded, 2)
        if not ids:
            return chunks
        selected = [chunk for chunk in store.get_chunks_by_ids(ids) if not chunk.hidden_picture]
        return list({c.id: c for c in [*keep, *selected, *chunks[-2:]]}.values())[:len(chunks)]

    def __len__(self) -> int:
        return len(self._chunk_ids)


# ---------------------------------------------------------------------------
# Public retrieval function
# ---------------------------------------------------------------------------

_SLIDE = re.compile(r"\bslide\s*#?\s*(\d{1,5})\b", re.I)
_LECTURE = re.compile(r"\blecture\s*(\d{1,5})\b", re.I)


_TABLE = re.compile(r"\b(?:tables?|rows?|columns?|cells?)\b", re.I)
_KEYWORD_CANDIDATES = 12


def _presentation_terms(question: str, *, include_figures: bool = False) -> str:
    if _SLIDE.search(question) or _TABLE.search(question) or multi_document_source_limit(question) or (not include_figures and is_figure_question(question)):
        return ""
    return keyword_expression(question)


def has_slide_request(query: str) -> bool:
    match = _SLIDE.search(query)
    if not match or _SLIDE.search(query, match.end()) or re.match(r"\s*(?:[-–,]|and|to)\s*\d", query[match.end():], re.I):
        return False
    normalized = query.casefold().replace("_", " ")
    lectures = _LECTURE.findall(normalized)
    return len(lectures) == 1 or (not lectures and ".pptx" in normalized)


def _located_slide(query: str, store: DocumentStore, top_k: int) -> list[Chunk] | None:
    if not has_slide_request(query):
        return None
    normalized = query.casefold().replace("_", " ")
    lectures = _LECTURE.findall(normalized)
    names = {sid: name.casefold().replace("_", " ") for sid, name in store.presentation_filenames().items()}
    sources = [sid for sid, name in names.items() if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", normalized)]
    if not sources and lectures and ".pptx" not in normalized:
        sources = [sid for sid, name in names.items() if lectures == _LECTURE.findall(name)]
    if len(sources) != 1:
        return []
    return store.chunks_on_slide(sources[0], int(_SLIDE.search(query)[1]), top_k)


def _include_named_pdf_match(paper: NamedPDF, chunks: list[Chunk], index: VectorIndex, store: DocumentStore) -> list[Chunk]:
    """Reserve one slot for a stronger phrase match, such as an appendix after references."""
    if len(paper.phrases) < 2:
        return chunks
    best = max((paper.overlap(c.text) for c in chunks if c.source_id == paper.source_id), default=0)
    if best == len(paper.phrases):
        return chunks
    indexed = set(index.chunk_ids)
    match = None
    for chunk_id, text in store.pdf_passage_texts(paper.source_id):
        if chunk_id in indexed and (score := paper.overlap(text)) > max(1, best):
            match, best = chunk_id, score
    if match and (chunk := store.get_chunk(match)) and chunk.source_id == paper.source_id:
        return [*chunks[:-1], chunk]
    return chunks


def _cover_sources(ranked: list[str], store: DocumentStore, limit: int) -> list[str]:
    """Pick the highest-ranked passage from each visible file, then fill unused slots."""
    sources = store.visible_chunk_sources()
    first: dict[str, str] = {}
    for cid in ranked:
        if cid in sources:
            first.setdefault(sources[cid], cid)
            if len(first) == limit:
                return list(first.values())
    chosen = dict.fromkeys(first.values())
    for cid in ranked:
        if cid in sources:
            chosen[cid] = None
            if len(chosen) == limit:
                break
    return list(chosen)


def _comparison_chunks(question: str, comparison: PDFComparison, index: VectorIndex, store: DocumentStore,
                       settings: dict, top_k: int) -> list[Chunk]:
    """Give both titles a candidate pool before fusion, sharing one query embedding."""
    keywords = settings.get("pdf_keyword_search") is True
    limit = _KEYWORD_CANDIDATES if keywords and top_k == 5 else top_k
    query = comparison.focus
    vector = query_embedding(index.embedder, query)
    if has_page_request(question):
        pages = [located_pdf_pages(question, index, store, limit, query_vector=vector, source_id=source) or []
                 for source in comparison.sources]
        return [c.model_copy(update={"pdf_match": "comparison"}) for c in interleave(pages)[:limit]]
    groups = []
    for source in comparison.sources:
        hits = index.search(query, limit, query_vector=vector, allowed_ids=store.pdf_chunk_ids(source))
        lexical = index.pdf_keyword_ids(store, query, limit, source) if keywords else []
        semantic = [cid for cid, _ in hits]
        fused = fuse_rankings(semantic, lexical, limit)
        groups.append(list(dict.fromkeys(semantic[:1] + lexical[:1] + fused)))
    chunks = store.get_chunks_by_ids(interleave(groups)[:limit])
    return [c.model_copy(update={"pdf_match": "comparison"}) for c in chunks]


def retrieve_dense(
    query: str,
    index: VectorIndex,
    store: DocumentStore,
    config: dict,
    *,
    query_vector: np.ndarray | None = None,
    presentation_keywords: bool = True,
) -> RetrievalResult:
    """
    Run a dense vector search and return a RetrievalResult.

    Args:
        query:  Raw user question.
        index:  A built/loaded VectorIndex.
        store:  DocumentStore for fetching full Chunk objects.
        config: Parsed config/llm.yaml.

    Returns:
        RetrievalResult with routing_mode="dense" and empty subgraph.
    """
    settings = config.get("vector_retriever", {})
    top_k = settings.get("top_k", 5)
    comparison = config.get("pdf_comparison")
    paper = config.get("pdf_paper")
    if config.get("pdf_unresolved"):
        return RetrievalResult(chunks=[], subgraph=[], routing_mode="dense")
    chunks = None
    if comparison:
        chunks = _comparison_chunks(query, comparison, index, store, settings, top_k)
    elif not paper:
        chunks = _located_slide(query, store, top_k)
    coverage = not paper and not comparison and all_documents(query, config)
    if chunks is None and has_page_request(query):
        page_limit = max(1, int(config.get("graph_retriever", {}).get("max_chunks", 80))) if coverage else top_k
        source_id = paper.source_id if paper else None
        across = coverage or bool(multi_document_source_limit(query))
        references = ()
        if not across and config.get("pdf_ranking", "auto") == "auto":
            references = tuple(reference_passages(query, index, store, source_id))
        chunks = located_pdf_pages(query, index, store, page_limit, query_vector=query_vector,
                                   source_id=source_id, across_files=across, references=references)
    if chunks is None:
        figure_keywords = settings.get("presentation_figure_keyword_search") is True and is_figure_question(query)
        slide_search = presentation_keywords and use_slide_context(query, config)
        facets = slide_search and settings.get("presentation_query_facets") is True
        use_keywords = presentation_keywords and top_k == 5 and (facets or figure_keywords or settings.get("presentation_keyword_search") is True)
        terms = _presentation_terms(query, include_figures=figure_keywords) if use_keywords else ""
        keywords = index.presentation_keyword_ids(store, terms) if terms else []
        limit = _KEYWORD_CANDIDATES if keywords or slide_search else top_k
        paper = None if coverage else paper or match_pdf_title(query, store.source_filenames())
        if (not paper and not coverage and single_pdf_reference(query)
                and not multi_document_source_limit(query) and not _SLIDE.search(query)):
            return RetrievalResult(chunks=[], subgraph=[], routing_mode="dense")
        source_id = paper.source_id if paper else None
        if paper:
            keywords = []
        search_pdf = top_k > 1 and not slide_search and store.has_pdf()
        if search_pdf and settings.get("pdf_keyword_search") is True:
            limit = max(limit, _KEYWORD_CANDIDATES)
            keywords = index.pdf_keyword_ids(store, query, limit, source_id) or keywords
        if coverage:
            limit = len(index)
        if paper:
            hits = index.search(query, limit, query_vector=query_vector, allowed_ids=store.pdf_chunk_ids(paper.source_id))
        else:
            hits = index.search(query, limit) if query_vector is None else index.search(query, limit, query_vector=query_vector)
        ids = [cid for cid, _ in hits]
        auto_pdf = (search_pdf and settings.get("pdf_keyword_search") is True
                    and config.get("pdf_ranking", "auto") == "auto"
                    and not coverage and not multi_document_source_limit(query))
        matches = supporting_passages(query, index, store, ids, source_id) if auto_pdf else {}
        slots = limit if coverage or slide_search or (auto_pdf and top_k == 5) else top_k
        if keywords:
            ids = fuse_rankings(ids, keywords, slots)
        else:
            ids = ids[:slots]
        if search_pdf:
            headings = store.pdf_section_starts(source_id)
            if headings:
                match = matching_heading(query, headings, set(index.chunk_ids))
                if match and match not in ids[:top_k]:
                    ids = list(dict.fromkeys([*ids[:top_k - 1], match, *ids[top_k - 1:]]))[:slots]
        if coverage:
            cap = max(1, int(config.get("graph_retriever", {}).get("max_chunks", 80)))
            ids = _cover_sources(ids, store, cap)
        chunks = store.get_chunks_by_ids(ids)
        if len(chunks) != len(ids):
            logger.warning("Skipping %d indexed chunks missing from the document store", len(ids) - len(chunks))

        chunks = [chunk for chunk in chunks if not chunk.hidden_picture]
        if slide_search and not all(chunk.is_presentation_slide for chunk in chunks):
            chunks = chunks[:top_k]
        elif facets and len(chunks) == _KEYWORD_CANDIDATES:
            chunks = index.add_complementary_slides(query, store, chunks)
        if paper and top_k > 0:
            chunks = _include_named_pdf_match(paper, chunks, index, store)
        if matches:
            priority = store.get_chunks_by_ids(list(matches)[:slots])
            chunks = [c.model_copy(update={"pdf_match": matches[c.id]})
                      for c in priority] + [c for c in chunks if c.id not in matches][:slots - len(priority)]

    chunks = [chunk.model_copy(update={"metadata": {**chunk.metadata, "retrieval_source": "dense", "dense_rank": rank}})
              for rank, chunk in enumerate(chunks, 1)]

    logger.debug(f"Dense retrieval: {len(chunks)} chunks for query '{query[:60]}'")
    return RetrievalResult(chunks=chunks, subgraph=[], routing_mode="dense")
