"""Reassemble retrieved PowerPoint passages with their original citation IDs."""
import re

from backend.db.document_store import DocumentStore
from backend.schemas import RetrievalResult
from backend.utils.context import context_chunks, generation_context_chars
from backend.utils.query_intent import all_documents, multi_document_source_limit


def use_slide_context(query: str, config: dict) -> bool:
    settings = config.get("vector_retriever", {})
    return (config.get("query_mode") == "fast" and settings.get("presentation_slide_context") is True
            and settings.get("top_k", 5) == 5 and not re.search(r"\bslide\s*#?\s*\d", query, re.I)
            and not multi_document_source_limit(query) and not all_documents(query, config))


def expand_ranked_slides(result: RetrievalResult, store: DocumentStore, query: str, config: dict) -> RetrievalResult:
    """Keep ranked slide order and original passage text, including for a truncated final passage."""
    ranked = {chunk.id: chunk for chunk in result.chunks}
    budget = generation_context_chars(query, config)
    ordered = {}
    slides = {}
    text_size = 0
    for hit in result.chunks:
        key = (hit.source_id, hit.metadata["slide_number"])
        if key in slides:
            continue
        slides[key] = len(ordered), hit
        members = store.chunks_on_slide(*key, limit=12)
        if not any(chunk.id == hit.id for chunk in members):
            members.insert(0, hit)
        for member in members:
            if member.id in ordered:
                continue
            match = ranked.get(member.id)
            if match is None:
                metadata = {k: v for k, v in member.metadata.items() if k not in {"dense_rank", "relevancy_score"}}
                match = member.model_copy(update={"metadata": {**metadata, "retrieval_source": "dense"}})
            ordered[member.id] = match
            text_size += len(member.text)
        if text_size >= budget:
            break
    expanded = result.model_copy(update={"chunks": list(ordered.values())})
    visible = context_chunks(expanded, budget, question=query, config=config)
    if visible:
        # Only the final visible slide can be cut short. Account for actual
        # headers, separators and the truncation notice before moving its hit.
        last = visible[-1]
        start, hit = slides[last.source_id, last.metadata["slide_number"]]
        if not any(c.id == hit.id and c.text == hit.text for c in visible[start:]):
            expanded.chunks.remove(hit)
            expanded.chunks.insert(start, hit)
            visible = context_chunks(expanded, budget, question=query, config=config)
    return result.model_copy(update={"chunks": [ordered[c.id] for c in visible]})
