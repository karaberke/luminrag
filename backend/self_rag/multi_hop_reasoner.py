"""
Stage 6 - Multi-Hop Reasoner: multi_hop_reasoner.py

Decomposes complex questions into sub-questions, retrieves and reflects on each,
then merges all evidence into a single RetrievalResult for the generator.

Public API:
    reason_with_retrieval(question, config, retrieve, force_routing_mode=None)
    reason(question, vector_index, graph_builder, store, embedder, config)
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from functools import partial

from pydantic import BaseModel, Field

from backend.llm import structured
from backend.retrieval.embedder import query_embedding
from backend.retrieval.named_pdf import match_pdf_title, single_pdf_reference
from backend.retrieval.pdf_comparison import resolve_pdf_scope
from backend.retrieval.pdf_references import has_reference
from backend.retrieval.pdf_pages import has_page_request
from backend.schemas import Chunk, GraphTriple, RetrievalResult
from backend.retrieval.query_router import route_query
from backend.retrieval.vector_retriever import has_slide_request, retrieve_dense
from backend.retrieval.graph_retriever import retrieve_graph
from backend.self_rag.self_rag_reflector import reflect_retrieval
from backend.utils.context import context_chunks
from backend.utils.query_intent import all_documents, multi_document_source_limit

logger = logging.getLogger(__name__)


class _Decomposition(BaseModel):
    sub_questions: list[str] = Field(min_length=1, max_length=8)


# ---------------------------------------------------------------------------
# Decomposition prompt
# ---------------------------------------------------------------------------

_DECOMPOSE_PROMPT = """\
You are a question decomposer for an educational QA system.

Complex question:
{question}

Break this into at most {max_sub} simpler, self-contained sub-questions that together
cover all aspects needed to answer the original question. If the question is already
simple, return it as-is in a list of one.

Respond with ONLY valid JSON (no markdown fences):
{{"sub_questions": ["<sub-question 1>", "<sub-question 2>", ...]}}\
"""


def _call_llm(prompt: str, cfg: dict) -> str:
    return structured(prompt, {"provider": "ollama", **cfg}, _Decomposition).model_dump_json()


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------

def _decompose(question: str, cfg: dict) -> list[str]:
    """
    Use LLM to decompose question into sub-questions.
    Falls back to [question] on any failure.
    """
    max_sub = cfg.get("max_sub_questions", 4)
    prompt = _DECOMPOSE_PROMPT.format(question=question, max_sub=max_sub)

    try:
        raw = _call_llm(prompt, cfg)
        text = raw.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text.strip())
        data = json.loads(text)
        sub_qs = data.get("sub_questions", [])
        if not isinstance(sub_qs, list) or not sub_qs:
            return [question]
        cleaned = [q for q in sub_qs[:max_sub] if isinstance(q, str) and q.strip()]
        return cleaned or [question]
    except Exception as exc:
        logger.warning(f"Decomposition failed: {exc} — treating as single question")
        return [question]


# ---------------------------------------------------------------------------
# Merging
# ---------------------------------------------------------------------------

def _merge_results(results: list[RetrievalResult]) -> RetrievalResult:
    """
    Merge multiple RetrievalResults into one.
    Chunks are deduplicated by id; triples by (head, relation, tail).
    Routing mode is 'hybrid' when both dense and graph evidence are present,
    'graph' if only graph results, 'dense' otherwise.
    """
    chunk_positions: dict[str, int] = {}
    seen_triple_keys: set[tuple] = set()
    seen_node_keys: set[str] = set()
    merged_chunks: list[Chunk] = []
    merged_triples: list[GraphTriple] = []
    merged_node_keys: list[str] = []

    for r in results:
        for chunk in r.chunks:
            if chunk.id not in chunk_positions:
                chunk_positions[chunk.id] = len(merged_chunks)
                merged_chunks.append(chunk)
            else:
                position = chunk_positions[chunk.id]
                existing = merged_chunks[position]
                sources = {existing.metadata.get("retrieval_source"), chunk.metadata.get("retrieval_source")}
                if "both" in sources or {"dense", "graph"} <= sources:
                    merged_chunks[position] = existing.model_copy(update={
                        "metadata": {**existing.metadata, "retrieval_source": "both"},
                    })
        for triple in r.subgraph:
            key = (triple.head, triple.relation, triple.tail)
            if key not in seen_triple_keys:
                seen_triple_keys.add(key)
                merged_triples.append(triple)
        for nkey in r.subgraph_node_keys:
            if nkey not in seen_node_keys:
                seen_node_keys.add(nkey)
                merged_node_keys.append(nkey)

    modes = {r.routing_mode for r in results}
    if "hybrid" in modes or ("dense" in modes and "graph" in modes):
        routing_mode = "hybrid"
    elif "graph" in modes:
        routing_mode = "graph"
    else:
        routing_mode = "dense"

    return RetrievalResult(
        chunks=merged_chunks,
        subgraph=merged_triples,
        routing_mode=routing_mode,
        subgraph_node_keys=merged_node_keys,
    )


def _retrieve_hybrid(
    sub_q: str,
    vector_index,
    graph_builder,
    store,
    embedder,
    config: dict,
    *,
    source_limit: int | None = None,
) -> RetrievalResult:
    """Merge dense and graph evidence in retrieval order."""
    # Reuse only within this retrieval and only across the same model instance.
    vector = None
    if embedder is not None and getattr(vector_index, "embedder", None) is embedder and graph_builder.graph:
        vector = query_embedding(embedder, sub_q)
    dense_result = retrieve_dense(sub_q, vector_index, store, config, query_vector=vector, presentation_keywords=False)
    graph_result = retrieve_graph(sub_q, graph_builder, store, embedder, config,
                                  query_vector=vector, source_limit=source_limit)
    return _merge_results([dense_result, graph_result])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def retrieve_for_mode(
    sub_question: str,
    mode: str,
    vector_index,
    graph_builder,
    store,
    embedder,
    config: dict,
    *,
    source_limit: int | None = None,
    automatic: bool = False,
) -> RetrievalResult:
    """Dispatch retrieval independently of the decomposition and reflection LLM calls."""
    if (automatic and vector_index is not None and config.get("pdf_ranking", "auto") == "auto"
            and config.get("vector_retriever", {}).get("pdf_keyword_search") is True and store.has_pdf()):
        sub_question = vector_index.correct_pdf_query(store, sub_question)
    if automatic and mode in {"graph", "hybrid"} and vector_index is not None:
        if graph_builder is None or not graph_builder.graph:
            mode = "dense"
        elif store.has_pdf():
            # Keep an explicit paper scoped before either branch can add other files.
            scoped = not source_limit and not all_documents(sub_question, config)
            mode = "dense" if scoped and match_pdf_title(sub_question, store.source_filenames()) else "hybrid"
    if mode == "hybrid":
        return _retrieve_hybrid(sub_question, vector_index, graph_builder, store, embedder, config,
                                source_limit=source_limit)
    if mode == "graph":
        result = retrieve_graph(sub_question, graph_builder, store, embedder, config, source_limit=source_limit)
        if not automatic or vector_index is None or any(c.text.strip() for c in result.chunks):
            return result
    return retrieve_dense(sub_question, vector_index, store, config)


def retrieval_config(question: str, config: dict, store, _routing_mode: str | None) -> dict:
    """Resolve file scope against the current workspace before decomposition."""
    if store is None:
        return {**config, "pdf_ranking": "all"} if all_documents(question, config) else config
    names = store.source_filenames("pdf") if store.has_pdf() else {}
    return resolve_pdf_scope(question, config, names)


def reason(
    question: str,
    vector_index,
    graph_builder,
    store,
    embedder,
    config: dict,
    force_routing_mode: str | None = None,
    *,
    retrieve_callback: Callable[[str, str], RetrievalResult] | None = None,
) -> RetrievalResult:
    """Run the reasoner with an existing collection of retrieval resources."""
    if retrieve_callback is None:
        config = retrieval_config(question, config, store, force_routing_mode)
        retrieve_callback = partial(
            retrieve_for_mode, vector_index=vector_index, graph_builder=graph_builder,
            store=store, embedder=embedder, config=config, source_limit=multi_document_source_limit(question) or None,
            automatic=force_routing_mode is None,
        )
    return reason_with_retrieval(question, config, retrieve_callback, force_routing_mode)


def reason_with_retrieval(
    question: str,
    config: dict,
    retrieve: Callable[[str, str], RetrievalResult],
    force_routing_mode: str | None = None,
) -> RetrievalResult:
    """Route subquestions, retrieve their evidence and merge the relevant results."""
    comparison = multi_document_source_limit(question) or all_documents(question, config)
    # A rewrite can lose a file, page or slide number. Search the stated location
    # directly and let answer verification check the final ranked passages.
    if config.get("pdf_unresolved"):
        return RetrievalResult(chunks=[], subgraph=[], routing_mode=force_routing_mode or "dense")
    located = bool(config.get("pdf_comparison") or config.get("pdf_paper") or has_page_request(question))
    if not located and not comparison:
        located = single_pdf_reference(question) or has_slide_request(question) or has_reference(question)
    fast = config.get("query_mode") == "fast"
    sub_questions = [question]
    if not fast and not located:
        sub_questions = list(dict.fromkeys(_decompose(question, config.get("multi_hop_reasoner", {}))))
    mode_for_all = force_routing_mode
    if mode_for_all is None:
        if located:
            mode_for_all = "dense"
        elif comparison:
            mode_for_all = "hybrid"

    results: list[RetrievalResult] = []
    routed_modes: set[str] = set()
    original = None

    for sub_q in sub_questions:
        mode = mode_for_all if mode_for_all is not None else route_query(sub_q, config)
        routed_modes.add(mode)

        if mode == "none":
            logger.debug(f"Sub-question routed to 'none', skipping: {sub_q!r}")
            continue

        result = retrieve(sub_q, mode)
        if sub_q == question:
            original = result

        # When the user forces a retrieval mode, skip the relevance gate — they
        # explicitly chose this path and expect results from it.
        if force_routing_mode is None and not fast and not located and any(chunk.text.strip() for chunk in result.chunks):
            verdict = reflect_retrieval(sub_q, result, config)
            if not verdict.is_relevant:
                # The retrieval check sees a short prefix before reranking. It
                # cannot reject a passage that never fit in that preview.
                budget = config.get("self_rag", {}).get("max_context_chars", 2000)
                preview = context_chunks(result, budget, question=sub_q, config=config)
                seen = {c.id for c, full in zip(preview, result.chunks) if c.text == full.text}
                remaining = [c for c in result.chunks if c.id not in seen or (sub_q == question and c.pdf_match)]
                if remaining:
                    results.append(result.model_copy(update={"chunks": remaining, "subgraph": [], "subgraph_node_keys": []}))
                continue

        results.append(result)

    if routed_modes == {"none"} and question not in sub_questions:
        # Conversational rewrites must not turn a factual request into an
        # unsourced chat. Recheck the user's words without another model call.
        mode = route_query(question, {"query_router": {"use_llm_fallback": False}})
        if mode != "none":
            return retrieve(question, mode)

    # A decomposition can drop a condition or even an entire requested part.
    # Include a bounded search for the original wording in the final rerank.
    if (original is None and force_routing_mode is None and config.get("query_mode") == "thorough"
            and config.get("pdf_ranking", "auto") == "auto" and routed_modes != {"none"}):
        original = retrieve(question, "dense")
        if original.chunks:
            results.insert(0, original.model_copy(update={"chunks": original.chunks[:5]}))

    if not results:
        logger.warning("No relevant results found across all sub-questions")
        # Preserve an intentional conversational route. A failed/irrelevant
        # retrieval attempt must still reach the source-grounded empty-result
        # guard rather than silently falling back to general knowledge.
        fallback_mode = force_routing_mode or ("none" if routed_modes == {"none"} else "dense")
        return RetrievalResult(chunks=[], subgraph=[], routing_mode=fallback_mode, subgraph_node_keys=[])

    return _merge_results(results)
