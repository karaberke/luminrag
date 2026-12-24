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
    seen_slides = set()
    text_size = 0
    for hit in result.chunks:
        key = (hit.source_id, hit.metadata["slide_number"])
        if key in seen_slides:
            continue
        seen_slides.add(key)
        members = store.chunks_on_slide(*key, limit=12)
        # A long introduction or a slide with many pictures may hide its winning passage.
        before_hit = 0
        for chunk in members:
            if chunk.id == hit.id:
                break
            before_hit += len(chunk.text) + 16
        else:
            members.insert(0, hit)
        if text_size + before_hit >= budget:
            members = [hit, *members]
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
    return result.model_copy(update={"chunks": [ordered[c.id] for c in visible]})
