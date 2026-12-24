"""Build the concept graph from document passages and authored presentation outlines."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from itertools import accumulate
from pathlib import Path

from backend.graph.graph_builder import ApplyResult, GraphBuilder
from backend.graph.graph_export import export_graph
from backend.graph.presentation_outline import add_presentation_outlines, presentation_sources
from backend.graph.schema import ProposalBundle
from backend.retrieval.embedder import Embedder
from backend.retrieval.graph_retriever import warm_up as warm_graph_retriever
from backend.schemas import Chunk
from backend.utils.environment import hosted_mode
from backend.utils.jobs import ingestion_workers, map_bounded
from backend.utils.paths import processed_data_dir
from backend.utils.text import is_outline_node
from backend.workspace import validate_workspace_data

logger = logging.getLogger(__name__)

_DOC_PREVIEW_CHARS = 3000


def _make_doc_preview(chunks: list[Chunk], filenames: list[str]) -> str:
    """Filename hint + concatenated chunk text, capped for the topic-extractor prompt."""
    header = "Source files: " + ", ".join(filenames) + "\n\n"
    parts = [header[:_DOC_PREVIEW_CHARS]]
    remaining = _DOC_PREVIEW_CHARS - len(parts[0])
    separator = ""
    for chunk in chunks:
        if remaining <= 0:
            break
        if not chunk.text or chunk.text.isspace():
            continue
        piece = (separator + chunk.text[:remaining])[:remaining]
        parts.append(piece)
        remaining -= len(piece)
        separator = "\n\n"
    return "".join(parts)


def _names_by_type(graph, node_type: str) -> list[str]:
    return [
        a.get("name", k) for k, a in graph.nodes(data=True)
        if a.get("node_type") == node_type and not is_outline_node(k)
    ]


def build_ingest_graph(
    all_chunks: list[Chunk],
    filenames: list[str],
    graph_path: Path,
    config: dict,
    graph_builder: GraphBuilder,
    embedder: Embedder,
    *,
    warm_cache: bool = True,
    context_chunks: list[Chunk] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ApplyResult:
    """Build and persist the candidate graph for a batch of newly ingested passages."""
    mode = config.get("graph_extraction", {}).get("powerpoint_mode", "outline")
    decks, model_chunks = presentation_sources(all_chunks, mode)
    passages = context_chunks if context_chunks is not None else all_chunks
    result = ApplyResult()
    if model_chunks:
        names = list(dict.fromkeys(str(chunk.metadata.get("original_filename") or chunk.source_id)
                                   for chunk in model_chunks)) if decks else filenames
        result = _apply_model_concepts(model_chunks, names, config, graph_builder, embedder, passages, on_progress)
    started = time.perf_counter()
    if decks:
        if on_progress:
            on_progress("Building presentation outlines…")
        add_presentation_outlines(graph_builder, decks, result, processed_data_dir(config))
        if hosted_mode():
            validate_workspace_data(passages, graph_builder.graph)

    pruned = graph_builder.prune_disconnected()
    if pruned:
        logger.info(f"Pruned {pruned} disconnected node(s) after ingestion")
    ratio_removed = graph_builder.prune_to_ratio()
    if any(ratio_removed.values()):
        graph_builder.prune_disconnected()

    graph_builder.save()
    export_graph(graph_builder.graph, graph_path)
    if warm_cache:
        warm_graph_retriever(graph_builder.graph, embedder)
        logger.info("Graph retriever re-warmed.")
    logger.info("Ingestion stage graph connections and export: %.3fs", time.perf_counter() - started)

    return result


def _apply_model_concepts(
    all_chunks: list[Chunk], filenames: list[str], config: dict, graph_builder: GraphBuilder,
    embedder: Embedder, context_chunks: list[Chunk], on_progress: Callable[[str], None] | None,
) -> ApplyResult:
    from backend.graph.topic_extractor import extract_topics
    from backend.graph.subtopic_extractor import extract_subtopics
    from backend.graph.content_synthesizer import synthesize_contents
    from backend.graph.chunk_extractor import extract_batch_concepts, extract_document_concepts
    from backend.graph._llm import SynonymResolver
    from backend.graph.semantic_linker import link_graph_changes, snapshot_linkable_texts
    from backend.llm import OutputTokenLimitError
    from backend.utils.chunking import graph_context_views, graph_document_batches, graph_passage_batches

    graph = graph_builder.graph
    previous_linkable_texts = snapshot_linkable_texts(graph)

    started = time.perf_counter()
    extraction_cfg = config.get("graph_extraction", {})
    mode = extraction_cfg.get("mode", "combined")
    if mode == "compact" and config.get("content_synthesizer", {}).get("provider") == "ollama":
        mode = extraction_cfg.get("local_mode", "combined")
        if mode not in {"combined", "compact"}:
            raise ValueError("graph_extraction.local_mode must be combined or compact.")
        if mode == "combined":
            # Local Ollama's OpenAI interface cannot raise its context window.
            # Retain the smaller existing path unless the operator opts in.
            extraction_cfg = {**extraction_cfg, "mode": mode,
                              "max_workers": min(4, int(extraction_cfg.get("max_workers", 4))),
                              "max_batch_passages": min(8, int(extraction_cfg.get("max_batch_passages", 8))),
                              "max_batch_chars": min(6000, int(extraction_cfg.get("max_batch_chars", 6000)))}
            config = {**config, "graph_extraction": extraction_cfg}
    workers = ingestion_workers(extraction_cfg)
    separate = mode == "separate"
    compact = mode == "compact"
    if on_progress:
        on_progress("Building document concepts…" if compact else "Identifying document topics…")
    source_groups: dict[str, list[Chunk]] = {}
    for chunk in all_chunks:
        source_groups.setdefault(chunk.source_id, []).append(chunk)

    def document_topics(chunks: list[Chunk]):
        names = [chunks[0].metadata.get("original_filename") or chunks[0].source_id]
        return extract_topics(
            _make_doc_preview(chunks, names), [chunk.id for chunk in chunks], config,
            existing_names=_names_by_type(graph, "topic"), embedder=embedder,
        )

    if compact:
        topic_proposals = []
        topics_by_source = {}
    elif separate:
        topic_proposals = extract_topics(
            _make_doc_preview(all_chunks, filenames), [chunk.id for chunk in all_chunks], config,
            existing_names=_names_by_type(graph, "topic"), embedder=embedder,
        )
        topics_by_source = {}
    else:
        topic_batches = map_bounded(document_topics, list(source_groups.values()), max_workers=workers)
        topics_by_source = {source_id: [proposal.name for proposal in proposals]
                            for source_id, proposals in zip(source_groups, topic_batches)}
        topic_proposals = [proposal for proposals in topic_batches for proposal in proposals]
    topic_names = [tp.name for tp in topic_proposals]
    if not compact:
        logger.info("Ingestion stage topics: %.3fs", time.perf_counter() - started)

    started = time.perf_counter()
    existing_subtopics = _names_by_type(graph, "subtopic")
    existing_titles = _names_by_type(graph, "content")
    sub_resolver = SynonymResolver(existing_subtopics, embedder, float(config.get("subtopic_extractor", {}).get("merge_threshold", .82)))
    content_resolver = SynonymResolver(existing_titles, embedder, float(config.get("content_synthesizer", {}).get("merge_threshold", .88)))

    def completed(stage: str, count: int, total: int, unit: str = "passages") -> None:
        if on_progress:
            on_progress(f"{stage} {count}/{total} {unit}…")

    no_content_ids: set[str] = set()
    if compact:
        topic_resolver = SynonymResolver(_names_by_type(graph, "topic"), embedder,
                                        float(config.get("topic_extractor", {}).get("merge_threshold", .85)))
        passage_batches = graph_document_batches(
            all_chunks, max_chars=extraction_cfg.get("max_batch_chars", 32000),
            max_passages=extraction_cfg.get("max_batch_passages", 64),
        )

        def extract(chunks: list[Chunk]):
            return extract_document_concepts(chunks, config, topic_resolver, sub_resolver, content_resolver)

        def extract_section(chunks: list[Chunk]):
            try:
                return [extract(chunks)]
            except OutputTokenLimitError:
                views = graph_context_views(chunks)
                if len(views) < 2:
                    raise

            # Split once near the character midpoint, keeping slide text and notes together.
            # Run the halves serially in the existing cancellation scope, without recursion.
            ends = list(accumulate(sum(len(chunk.text) for chunk in view) for view in views))
            split = min(range(1, len(views)), key=lambda i: abs(2 * ends[i - 1] - ends[-1]))
            cut = sum(len(view) for view in views[:split])
            logger.info("Graph extraction reached its output limit. Splitting this section into two requests.")
            return map_bounded(extract, [chunks[:cut], chunks[cut:]], max_workers=1)

        completed("Building concepts", 0, len(passage_batches), "document sections")
        sections = map_bounded(
            extract_section, passage_batches, max_workers=workers,
            on_completed=lambda count, total: completed("Building concepts", count, total, "document sections"),
        )
        batches = [batch for section in sections for batch in section]
        topic_proposals = [proposal for batch in batches for proposal in batch.topics]
        subtopic_proposals = [proposal for batch in batches for proposal in batch.subtopics]
        content_proposals = [proposal for batch in batches for proposal in batch.contents]
        no_content_ids = {cid for batch in batches for cid in batch.no_content_chunk_ids}
        no_content_ids.difference_update(cid for proposal in content_proposals for cid in proposal.evidence_chunk_ids)
    elif separate:
        subtopic_proposals = extract_subtopics(
            all_chunks, topic_names, config, existing_names=existing_subtopics,
            embedder=embedder, on_completed=lambda count, total: completed("Mapping subtopics", count, total),
        )
        subs_by_chunk: dict[str, list[str]] = {}
        for proposal in subtopic_proposals:
            for cid in proposal.source_chunk_ids:
                subs_by_chunk.setdefault(cid, []).append(proposal.name)
        batches = map_bounded(
            lambda chunk: synthesize_contents(
                chunk, subs_by_chunk.get(chunk.id, []), topic_names, config,
                existing_titles=existing_titles, embedder=embedder, synonym_resolver=content_resolver,
            ), all_chunks, max_workers=workers,
            on_completed=lambda count, total: completed("Building concept cards", count, total),
        )
        content_proposals = [proposal for batch in batches for proposal in batch]
    else:
        passage_batches = graph_passage_batches(
            all_chunks, max_chars=extraction_cfg.get("max_batch_chars", 6000),
            max_passages=extraction_cfg.get("max_batch_passages", 8),
        )
        completed("Building concepts", 0, len(passage_batches), "batches")
        batches = map_bounded(
            lambda chunks: extract_batch_concepts(
                chunks, topics_by_source[chunks[0].source_id], config, sub_resolver, content_resolver,
            ), passage_batches, max_workers=workers,
            on_completed=lambda count, total: completed("Building concepts", count, total, "batches"),
        )
        subtopic_proposals = [proposal for batch in batches for proposal in batch.subtopics]
        content_proposals = [proposal for batch in batches for proposal in batch.contents]
        no_content_ids = {cid for batch in batches for cid in batch.no_content_chunk_ids}
        no_content_ids.difference_update(cid for proposal in subtopic_proposals for cid in proposal.source_chunk_ids)
        no_content_ids.difference_update(cid for proposal in content_proposals for cid in proposal.evidence_chunk_ids)
    logger.info("Ingestion stage concepts: %.3fs (%d passages, %d workers)",
                time.perf_counter() - started, len(all_chunks), workers)
    logger.info("Topics: %d", len(topic_proposals))
    logger.info("Subtopics: %d; Contents: %d", len(subtopic_proposals), len(content_proposals))

    if on_progress:
        on_progress("Applying concepts and verifying connections…")

    apply_result = graph_builder.apply_proposals(
        ProposalBundle(
            topics=topic_proposals,
            subtopics=subtopic_proposals,
            contents=content_proposals,
        )
    )
    if no_content_ids:
        apply_result.warnings.append(f"{len(no_content_ids)} passage(s) had no teachable concepts; they remain searchable as source text.")
    if hosted_mode():
        # Reject an oversized candidate before similarity work or paid linking.
        validate_workspace_data(context_chunks, graph_builder.graph)

    related_proposals = link_graph_changes(
        graph, previous_linkable_texts, embedder, config,
        chunks=context_chunks,
    )
    logger.info(f"RELATED_TO proposals: {len(related_proposals)}")

    if related_proposals:
        rr = graph_builder.apply_proposals(ProposalBundle(related=related_proposals))
        apply_result.related_edges_added += rr.related_edges_added
        apply_result.related_edges_merged += rr.related_edges_merged
        apply_result.warnings.extend(rr.warnings)

    return apply_result
