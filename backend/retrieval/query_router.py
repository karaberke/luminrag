"""
Stage 3 - Query Routing: query_router.py

Decides which retrieval mode to use for a given question:
  "dense"  — single-hop factual lookup (vector DB)
  "graph"  — relational/multi-concept query (knowledge graph traversal)
  "hybrid" — explicit comparison/summary across several documents (heuristic only)
  "none"  — no retrieval needed (trivial input, greeting, etc.)

Two-pass hybrid approach:
  Pass 1: Heuristic rules — instant, no LLM call, covers obvious cases.
  Pass 2: LLM fallback   — only invoked when heuristics are ambiguous.
                            Can be disabled via config (use_llm_fallback: false).

Public API:
    mode = route_query(question, config)
"""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel

from backend.llm import structured
from backend.schemas import RoutingMode
from backend.utils.query_intent import multi_document_source_limit

logger = logging.getLogger(__name__)


class _RoutingDecision(BaseModel):
    mode: RoutingMode


# ---------------------------------------------------------------------------
# Heuristic signal tables
# ---------------------------------------------------------------------------

# Common words that don't count toward "content word" length.
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did",
    "can", "could", "would", "should", "will", "have", "has", "had",
    "be", "been", "being", "i", "you", "he", "she", "it", "we", "they",
    "me", "him", "her", "us", "them", "my", "your", "his", "its", "our",
    "in", "on", "at", "of", "to", "for", "with", "by", "from", "about",
    "into", "that", "this", "these", "those", "and", "or", "but", "not",
    "also", "just", "very", "please",
})

_GREETING_RE = re.compile(
    r"(?:(?:hi|hello|hey)(?: there)?|ok(?:ay)?|good (?:morning|afternoon|evening)"
    r"|(?:thanks|thank you)(?: (?:so much|very much|a lot))?(?: for (?:the |your )?help)?)\b"
)
_SMALL_TALK_RE = re.compile(r"how are you(?: doing)?(?: today)?")

# Questions that map deterministically to "dense" (single-hop factual).
_DENSE_PREFIXES = (
    "what is ", "what are ", "what was ", "what were ",
    "define ", "definition of ",
    "who is ", "who was ", "who invented ", "who discovered ",
    "when did ", "when was ", "when were ",
    "where is ", "where was ",
    "list ", "name ", "give an example of ",
    "how many ", "how much ",
    "which ",
)

# Questions that map deterministically to "graph" (multi-hop relational).
_GRAPH_PREFIXES = (
    "why ",
    "how does ", "how do ", "how did ", "how would ",
    "explain ", "describe the relationship",
    "compare ", "contrast ",
    "what is the difference", "what are the differences",
    "what is the relationship", "what is the connection",
    "what causes ", "what effect ",
    "in what way",
)

# Phrases anywhere in the question that strongly signal multi-hop reasoning.
_GRAPH_SIGNAL_RE = re.compile(
    r"\b(?:compared to|in comparison|difference between|relationship between|connection between"
    r"|affect(?:s|ed|ing)?|effect on|impact on|leads to|results in|causes|in terms of|with respect to"
    r"|similar to|as opposed to|contrast between|trade-offs?|why does|why do|why is)\b"
)

# ---------------------------------------------------------------------------
# Heuristic classifier
# ---------------------------------------------------------------------------

def _content_words(question: str) -> list[str]:
    tokens = re.findall(r"\b[a-z]+\b", question.lower())
    return [t for t in tokens if t not in _STOPWORDS]


def _classify_heuristic(question: str) -> RoutingMode | None:
    """
    Return a RoutingMode when heuristics are confident, None when ambiguous.
    Ambiguous questions are escalated to the LLM fallback.

    Order matters: prefix/signal checks run before length check so that
    short but well-formed questions ("What is RAG?") are never mislabelled.
    """
    q = question.strip()
    if not q:
        return "none"

    q_lower = q.lower()
    # Only a complete social exchange can bypass source grounding. Classify
    # the request after the greeting, but leave the retrieval query intact.
    greeting = _GREETING_RE.match(q_lower)
    if greeting:
        q_lower = q_lower[greeting.end():].strip(" \t\r\n.,!?;:–—-")
        if not q_lower or _SMALL_TALK_RE.fullmatch(q_lower) or _GREETING_RE.fullmatch(q_lower):
            return "none"

    # An explicit comparison across several documents needs both dense
    # coverage of every source and graph relations; "how do" alone must not
    # narrow it to graph topics from one document.
    if multi_document_source_limit(q):
        return "hybrid"

    # Graph signals first — "why does X affect Y?" beats any other pattern
    if any(q_lower.startswith(p) for p in _GRAPH_PREFIXES):
        return "graph"
    if _GRAPH_SIGNAL_RE.search(q_lower):
        return "graph"

    # Dense signals — "What is X?", "Define Y", etc.
    if any(q_lower.startswith(p) for p in _DENSE_PREFIXES):
        return "dense"

    # A short topic or a request with a casual preamble still needs sources.
    if greeting or len(_content_words(q)) < 3:
        return "dense"

    return None  # ambiguous — defer to LLM


# ---------------------------------------------------------------------------
# LLM fallback classifier
# ---------------------------------------------------------------------------

_LLM_PROMPT = """\
You are a query classifier for an educational QA system.

Classify the following question into exactly one of these categories:
- "dense": factual, single-concept questions (What is X? Define Y. Who invented Z?)
- "graph": relational or multi-concept questions that require reasoning across \
multiple topics (Why does X cause Y? Compare A and B. How does X affect Y in context of Z?)
- "none": not a domain question, too vague, or a greeting

Question: {question}

Reply with ONLY one word: dense, graph, or none.\
"""

def _classify_llm_ollama(question: str, cfg: dict) -> RoutingMode:
    return structured(_LLM_PROMPT.format(question=question) + '\nReturn JSON with a mode field.',
                      {**cfg, "provider": "ollama"}, _RoutingDecision).mode


def _classify_llm_anthropic(question: str, cfg: dict) -> RoutingMode:
    return structured(_LLM_PROMPT.format(question=question) + '\nReturn JSON with a mode field.',
                      {**cfg, "provider": "anthropic"}, _RoutingDecision).mode


def _classify_llm(question: str, cfg: dict) -> RoutingMode:
    try:
        provider = cfg.get("provider", cfg.get("llm_provider", "ollama"))
        if provider == "ollama":
            return _classify_llm_ollama(question, cfg)
        if provider == "anthropic":
            return _classify_llm_anthropic(question, cfg)
        return structured(_LLM_PROMPT.format(question=question) + '\nReturn JSON with a mode field.',
                          cfg, _RoutingDecision).mode
    except Exception as exc:
        logger.warning("LLM routing unavailable (%s); defaulting to dense", type(exc).__name__)
        return "dense"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _is_fast_exercise(question: str) -> bool:
    """Recognize exercises that explicitly ask for calculation or selections."""
    text = question.casefold()
    return (("(a)" in text and "(b)" in text)
            or (re.search(r"\ba[.)]\s+", text) is not None and re.search(r"\bb[.)]\s+", text) is not None)
            or (re.search(r"\b(?:calculate|compute|evaluate numerically)\b", text) is not None
                and any(character.isdigit() for character in text)))


def route_query(question: str, config: dict) -> RoutingMode:
    """
    Determine the retrieval mode for a question.

    Args:
        question: Raw user question string.
        config:   Parsed contents of config/llm.yaml.

    Returns:
        "dense"  — use vector retrieval.
        "graph"  — use knowledge graph traversal.
        "none"   — no retrieval; answer directly or decline.
    """
    if not question or not question.strip():
        return "none"

    cfg = config.get("query_router", {})

    mode = _classify_heuristic(question)
    if mode is not None:
        logger.debug(f"Heuristic routed '{question[:60]}' → {mode}")
        return mode

    if config.get("query_mode") == "fast" and _is_fast_exercise(question):
        return "dense"

    if cfg.get("use_llm_fallback", True):
        mode = _classify_llm(question, cfg)
        logger.debug(f"LLM routed '{question[:60]}' → {mode}")
        return mode

    # Heuristic inconclusive + LLM disabled → conservative default
    logger.debug(f"Heuristic inconclusive, LLM disabled → dense")
    return "dense"
