"""
Stage 7 - Generation: generator.py

Selects the appropriate prompt template, formats context from the retrieval
result, calls the configured LLM, runs a post-generation Self-RAG reflection,
and returns a structured GenerationResult.

Public API:
    generate(question, retrieval_result, config) -> GenerationResult
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from backend.llm import structured
from backend.schemas import ProposedQuote as _AnswerCitation
from backend.schemas import GenerationResult, ReflectionVerdict, RetrievalResult
from backend.self_rag.self_rag_reflector import reflect_answer
from backend.utils.context import generation_context_chars, prepare_context
from backend.generation.prompts import (
    DENSE_RAG_PROMPT,
    GRAPH_RAG_PROMPT,
    HYBRID_RAG_PROMPT,
    NO_EVIDENCE_ANSWER,
    NO_RETRIEVAL_PROMPT,
    SYSTEM_PROMPT,
    UNSUPPORTED_ANSWER,
)

logger = logging.getLogger(__name__)


class _AnswerOutput(BaseModel):
    citations: list[_AnswerCitation] = Field(max_length=32)
    answer: str = Field(min_length=1, description="The complete Markdown answer, preserving numbered citations [N].")


_CITATION_INSTRUCTIONS = """\
Return the answer and its source quotes together in the required JSON object.
Select supporting quotes first, then write only the answer those quotes support.
The answer field contains the complete Markdown answer with [N] source references.
For each source referenced in the answer, include one citations entry with its
source_number N and a short exact supporting sentence copied from passage [N].
Copy spelling, punctuation and words exactly; never paraphrase or combine separate
sentences into a quote. Cite only numbered passages shown in retrieved_context.
If no passage supports a claim, say so. With no retrieved passages, citations is [].
"""

_FAST_ANSWER_INSTRUCTIONS = """\
Keep the answer concise: aim for around 150-200 words, shorter for simple questions.
Still answer the question completely and use math where needed. Include every
source reference needed to support the answer, with only the short exact quotes
needed for those sources. The length is a guideline, never a reason to omit
necessary evidence, sources or claims.
"""

# Room for a complete structured answer with quotes; explicit settings win.
DEFAULT_GENERATION_MAX_TOKENS = 4096

# ---------------------------------------------------------------------------
# Context formatters
# ---------------------------------------------------------------------------

def _format_relationships(result: RetrievalResult, max_chars: int | None = None) -> str:
    """Keep hierarchy explicit; semantic connections carry no named predicate."""
    if not result.subgraph:
        return "(no connections retrieved)" if max_chars is None else "(no connections retrieved)"[:max(0, max_chars)]
    lines: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for triple in result.subgraph:
        if triple.relation in {"HAS_SUBTOPIC", "HAS_CONTENT"}:
            identity = ("hierarchy", triple.head, triple.tail)
            line = f"- {triple.head} → {triple.tail} (hierarchy)"
        else:
            head, tail = sorted((triple.head, triple.tail))
            identity = ("association", head, tail)
            line = f"- {head} — {tail} (association)"
        if identity not in seen:
            lines.append(line)
            seen.add(identity)
    text = "\n".join(lines)
    if max_chars is None or len(text) <= max_chars:
        return text
    notice = "... (connections truncated)"
    budget = max(0, max_chars - len(notice) - 1)
    included: list[str] = []
    total = 0
    for line in lines:
        size = len(line) + bool(included)
        if total + size > budget:
            break
        included.append(line)
        total += size
    if len(notice) <= max_chars:
        included.append(notice)
    return "\n".join(included)


# ---------------------------------------------------------------------------
# LLM callers
# ---------------------------------------------------------------------------

def _call_ollama(prompt: str, system: str, cfg: dict) -> _AnswerOutput:
    return structured(prompt, {**cfg, "provider": "ollama"}, _AnswerOutput, system=system)


def _call_anthropic(prompt: str, system: str, cfg: dict) -> _AnswerOutput:
    return structured(prompt, {**cfg, "provider": "anthropic"}, _AnswerOutput, system=system)


def _call_llm(prompt: str, system: str, cfg: dict) -> _AnswerOutput:
    provider = cfg.get("provider", "ollama")
    if provider == "ollama":
        return _call_ollama(prompt, system, cfg)
    if provider == "anthropic":
        return _call_anthropic(prompt, system, cfg)
    if provider == "openrouter":
        cfg = {"structured_mode": "md_json", **cfg}
    return structured(prompt, cfg, _AnswerOutput, system=system)


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_prompt(
    question: str,
    result: RetrievalResult,
    max_chars: int,
    context: str,
) -> str:
    """Select and fill the appropriate prompt template."""
    mode = result.routing_mode

    if mode == "none":
        return NO_RETRIEVAL_PROMPT.format(question=question)

    if mode in {"graph", "hybrid"}:
        template = GRAPH_RAG_PROMPT if mode == "graph" else HYBRID_RAG_PROMPT
        return template.format(
            question=question,
            context=context,
            relationships=_format_relationships(result, max_chars),
        )

    return DENSE_RAG_PROMPT.format(question=question, context=context)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate(
    question: str,
    retrieval_result: RetrievalResult,
    config: dict,
) -> GenerationResult:
    """
    Generate an answer for the question using the retrieval result.

    Steps:
      1. Build a prompt (dense / graph / no-retrieval) from the retrieval result.
      2. Call the configured LLM.
      3. Resolve citations and supporting quotes against the numbered passages.
      4. Run reflect_answer (Self-RAG post-generation gate).
      5. Return GenerationResult.

    Args:
        question:         Raw user question.
        retrieval_result: Output of retrieval (or multi-hop reasoner).
        config:           Parsed config/llm.yaml.

    Returns:
        GenerationResult with answer, routing_mode, reflection, evidence_chunk_ids.
    """
    cfg = {"model_role": "smart", "max_tokens": DEFAULT_GENERATION_MAX_TOKENS, **config.get("generator", {})}
    max_chars = generation_context_chars(question, config)

    context = prepare_context(retrieval_result, max_chars, question=question)
    if context.requires_sources and not any(chunk.text.strip() for chunk in context.chunks):
        # Retrieval and its source filters must not silently become a general-
        # knowledge answer. With no usable evidence, neither generation nor
        # answer reflection can supply grounded facts, so spend no provider call.
        return GenerationResult(
            answer=NO_EVIDENCE_ANSWER,
            routing_mode=retrieval_result.routing_mode,
            reflection=ReflectionVerdict(
                needs_retrieval=True, is_relevant=False, is_supported=False,
                is_useful=False, reasoning="No supporting source passage was available for a grounded answer.",
                verification_status="skipped",
            ),
            evidence_chunk_ids=[], citations=[],
        )
    prompt = _build_prompt(question, retrieval_result, max_chars, context.text)
    cited_ids: list[str] = []
    citations = []

    system = SYSTEM_PROMPT + "\n\n" + _CITATION_INSTRUCTIONS
    if config.get("query_mode") == "fast":
        system += "\n" + _FAST_ANSWER_INSTRUCTIONS

    failed = False
    try:
        output = _call_llm(prompt, system, cfg)
        answer = output.answer
        cited_ids = context.cited_chunk_ids(answer)
        citations = context.verified_quotes(output.citations, cited_ids)
    except Exception as exc:
        failed = True
        logger.error(f"LLM generation failed: {exc}")
        answer = (
            "I'm sorry, I was unable to generate a response at this time. "
            "Please try again later."
        )

    if failed:
        # Reflecting on a provider-error placeholder wastes another paid call.
        reflection = ReflectionVerdict(needs_retrieval=bool(retrieval_result.chunks), is_relevant=True,
                                       is_supported=False, is_useful=False, reasoning="Answer generation was unavailable.",
                                       verification_status="unavailable")
    elif config.get("query_mode") == "fast":
        reflection = ReflectionVerdict(needs_retrieval=bool(retrieval_result.chunks), is_relevant=False,
                                       is_supported=False, is_useful=False, reasoning="Fast mode: answer verification was not run.",
                                       verification_status="skipped")
    else:
        reflection = reflect_answer(question, context, answer, config)
        if (context.requires_sources and reflection.verification_status == "verified"
                and not reflection.is_supported):
            # A failed source check must not leave the known unsupported claim
            # as the answer. Keep the retrieved passages available to inspect.
            answer = UNSUPPORTED_ANSWER
            cited_ids = []
            citations = []

    logger.debug(
        f"Generated answer ({len(answer)} chars) — "
        f"supported={reflection.is_supported} useful={reflection.is_useful} "
        f"citations={len(cited_ids)}"
    )

    return GenerationResult(
        answer=answer,
        routing_mode=retrieval_result.routing_mode,
        reflection=reflection,
        evidence_chunk_ids=cited_ids,
        citations=citations,
    )
