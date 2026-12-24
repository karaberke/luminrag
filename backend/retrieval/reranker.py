"""
Reranker: re-scores retrieved chunks against the original query using a
cross-encoder model, applies an optional relevancy cutoff, and caps the
source count.

Cross-encoders (unlike bi-encoders) take the full (query, passage) pair and
produce a single calibrated relevance logit, which we map to (0, 1) via
sigmoid.  Scores are much more meaningful than raw cosine similarity from the
embedding model.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (~91 MB, CPU-friendly).
Lazy-loaded on first call and cached for the process lifetime.

Public API:
    chunks = rerank(query, chunks, config, min_relevancy, max_sources)
"""

from __future__ import annotations

from collections import deque
import logging
import math
import os
import threading

from backend.retrieval.named_pdf import named_pdf, pdf_heading
from backend.retrieval.pdf_evidence import prioritize_passages
from backend.schemas import Chunk
from backend.utils.models import pinned_model_path
from backend.utils.query_intent import all_documents, multi_document_source_limit
from backend.utils.resources import (
    NATIVE_CPU_MEM_ARENA,
    ModelResourcesBusy,
    reserve_model_resource,
    reserve_native_inference,
)

logger = logging.getLogger(__name__)

_cross_encoder = None
_loaded_model_name: str | None = None
_inference_lock = threading.RLock()

_DEFAULT_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
# FastEmbed's default of 64 pairs exceeds a 2 GiB container at 512 tokens.
RERANK_BATCH_SIZE = 8
_PDF_NEAR_TIE = 0.02


def _get_cross_encoder(model_name: str):
    global _cross_encoder, _loaded_model_name
    if model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2":
        model_name = _DEFAULT_MODEL
    if _cross_encoder is None or _loaded_model_name != model_name:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        logger.info(f"Loading cross-encoder '{model_name}' …")
        threads = min(8, max(1, int(os.getenv("LUMIN_MODEL_THREADS", "2"))))
        # Callers hold _inference_lock; the shared native gate nests inside it.
        with reserve_native_inference():
            _cross_encoder = TextCrossEncoder(model_name=model_name, threads=threads,
                                             specific_model_path=str(pinned_model_path(model_name)),
                                             enable_cpu_mem_arena=NATIVE_CPU_MEM_ARENA)
        _loaded_model_name = model_name
        logger.info("Cross-encoder ready.")
    return _cross_encoder


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp = math.exp(x)
    return exp / (1.0 + exp)


def _cap(items: list, max_sources: int | None) -> list:
    return items if max_sources is None else items[:max(0, max_sources)]


def _source_representatives_first(scored: list[tuple[Chunk, float]], source_limit: int) -> list[tuple[Chunk, float]]:
    """Move the best eligible passage of up to source_limit sources to the front.

    Only reorders already scored and filtered candidates; the rest keep their
    stable score order, so a later cap keeps every requested document first.
    """
    first: list[int] = []
    seen: set[str] = set()
    for index, (chunk, _) in enumerate(scored):
        if len(seen) >= source_limit:
            break
        if chunk.source_id not in seen:
            seen.add(chunk.source_id)
            first.append(index)
    chosen = set(first)
    return [scored[index] for index in first] + [item for index, item in enumerate(scored) if index not in chosen]


def _balance_pdf_near_ties(scored: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
    """Let each PDF's first positive hit pass only near-tied repeats, in linear time."""
    seen: set[str] = set()
    repeats: deque[tuple[Chunk, float]] = deque()
    ordered = []
    for chunk, score in scored:
        if score <= 0 or chunk.source_id in seen:
            repeats.append((chunk, score))
            continue
        seen.add(chunk.source_id)
        # Compare against each repeat's original four-decimal score so near
        # ties cannot chain together and displace a clearly stronger passage.
        ceiling = round(score + _PDF_NEAR_TIE, 4)
        while repeats and repeats[0][1] > ceiling:
            ordered.append(repeats.popleft())
        ordered.append((chunk, score))
    ordered.extend(repeats)
    return ordered


def _rank_sources(query: str, scored: list[tuple[Chunk, float]], config: dict) -> list[tuple[Chunk, float]]:
    """Apply the selected source policy only to passages that passed the cutoff."""
    retrieved = scored
    scored = sorted(scored, key=lambda item: item[1], reverse=True)
    strategy = config.get("pdf_ranking", "auto")
    if not scored or strategy == "relevance":
        return scored
    if all_documents(query, config):
        return _source_representatives_first(scored, len(scored))
    if strategy == "auto" and (source_limit := multi_document_source_limit(query)):
        return _source_representatives_first(scored, source_limit)
    if paper := named_pdf(query, (c for c, _ in scored)):
        # Preserve model order for equal phrase coverage within a named paper.
        scored = sorted(scored, key=lambda item: paper.overlap(item[0].text) if item[0].source_id == paper.source_id else 0,
                        reverse=True)
    elif all(getattr(c, "modality", None) == "pdf" for c, _ in scored):
        scored = _balance_pdf_near_ties(scored)
    return prioritize_passages(scored, retrieved) if strategy == "auto" else scored


def _degraded(
    chunks: list[Chunk],
    exc: Exception,
    min_relevancy: float,
    max_sources: int | None,
) -> list[Chunk]:
    """
    Without scores, a positive cutoff fails closed. When no cutoff was
    requested, preserve retrieval order and still enforce max_sources.
    """
    if min_relevancy > 0.0:
        logger.error(
            "Cross-encoder failed (%s); returning no passages because min_relevancy=%.2f cannot be verified without scores.",
            type(exc).__name__, min_relevancy,
        )
        return []
    capped = _cap(chunks, max_sources)
    logger.error(
        f"Cross-encoder failed ({exc}); degraded mode: returning {len(capped)}/"
        f"{len(chunks)} chunks in retrieval order, max_sources={max_sources}, "
        "no relevancy cutoff requested."
    )
    return capped


def rerank(
    query: str,
    chunks: list[Chunk],
    config: dict,
    min_relevancy: float = 0.0,
    max_sources: int | None = None,
) -> list[Chunk]:
    """
    Re-score chunks against *query* with a cross-encoder, filter, sort, cap.

    Args:
        query:          The original user question (not sub-questions).
        chunks:         Merged chunks from multi-hop retrieval.
        config:         Reads reranker.model and the pdf_ranking policy.
        min_relevancy:  Drop chunks whose sigmoid(logit) < this threshold.
                        0.0 keeps everything.  Meaningful range ~0.3–0.7.
        max_sources:    Maximum chunks to return.  None = no cap.

    Returns:
        Filtered, sorted list of Chunk objects.  Each chunk has
        ``metadata["relevancy_score"]`` set to sigmoid(logit) in (0, 1).
        Returns an empty list when all chunks fall below min_relevancy,
        or when a positive cutoff cannot be checked after model failure.
        The generator then reports that no supporting passage was found.
    """
    if not chunks:
        return chunks

    model_name = config.get("reranker", {}).get("model", _DEFAULT_MODEL)

    try:
        # Queries now generate independently of the knowledge-state lock.
        # Keep lazy loading and mutable model/tokenizer access serialized
        # without blocking graph reads, edits, or upload publication.
        with reserve_model_resource(_inference_lock):
            ce = _get_cross_encoder(model_name)
        # The cross-encoder scores text pairs. Multiple source IDs can cite
        # identical text, and similarly sized pairs need less padding per batch.
        passages = [f"{heading}\n{c.text}" if (heading := pdf_heading(c)) else c.text for c in chunks]
        texts = list(dict.fromkeys(passages))
        if len(texts) > RERANK_BATCH_SIZE:
            texts.sort(key=len)
        scores_by_text = {}
        # Release both locks between bounded batches so no reservation spans
        # every candidate; model lock first, shared native gate second.
        for start in range(0, len(texts), RERANK_BATCH_SIZE):
            batch = texts[start:start + RERANK_BATCH_SIZE]
            with reserve_model_resource(_inference_lock), reserve_native_inference():
                for text, raw in zip(batch, ce.rerank(query, batch, batch_size=RERANK_BATCH_SIZE), strict=True):
                    score = float(raw)
                    if not math.isfinite(score):
                        raise ValueError("Reranker returned a non-finite score.")
                    scores_by_text[text] = round(_sigmoid(score), 4)
    except ModelResourcesBusy:
        # Contention is retryable; never mistake it for "no relevant passage".
        raise
    except Exception as exc:
        return _degraded(chunks, exc, min_relevancy, max_sources)

    scored: list[tuple[Chunk, float]] = []
    for chunk, passage in zip(chunks, passages, strict=True):
        sig = scores_by_text[passage]
        annotated = chunk.model_copy(
            update={"metadata": {**chunk.metadata, "relevancy_score": sig}}
        )
        scored.append((annotated, sig))

    before = len(scored)
    if min_relevancy > 0.0:
        scored = [(c, s) for c, s in scored if s >= min_relevancy]
        dropped = before - len(scored)
        if dropped:
            logger.info(
                f"Reranker: dropped {dropped}/{before} chunks below "
                f"min_relevancy={min_relevancy:.2f}"
            )

    scored = _cap(_rank_sources(query, scored, config), max_sources)

    logger.debug(
        f"Reranker: {before} → {len(scored)} chunks "
        f"(min_relevancy={min_relevancy}, max_sources={max_sources})"
    )
    return [c for c, _ in scored]
