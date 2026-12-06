"""Request-scoped discovery of chat models for the settings picker."""

from __future__ import annotations

import asyncio
import json
import re

import httpx
from fastapi import HTTPException, Request

from backend.credentials import MODEL_ID, is_hosted, valid_provider_key
from backend.llm import ANTHROPIC_BASE_URL, OLLAMA_CLOUD_BASE_URL, OPENAI_BASE_URL, ollama_base_url

MODEL_CATALOG_PATH = "/api/llm/models"
_MAX_PAGE_BYTES = 4 * 1024 * 1024
_MAX_MODELS = 1000
_OPENAI_SPECIALIZED = re.compile(r"(?:^|-)(?:audio|realtime|image|transcribe|tts|search|codex|instruct|deep-research|pro|live)(?:-|$)")


def _catalog_request(provider: str, key: str, config: dict) -> tuple[str, dict]:
    if provider in {"anthropic", "openai"}:
        if not valid_provider_key(key):
            raise HTTPException(401, "Enter a valid provider key to list models.")
        if provider == "anthropic":
            return ANTHROPIC_BASE_URL + "/v1/models", {"x-api-key": key, "anthropic-version": "2023-06-01"}
        return OPENAI_BASE_URL + "/models", {"Authorization": f"Bearer {key}"}
    if provider == "ollama_cloud":
        return OLLAMA_CLOUD_BASE_URL.removesuffix("/v1") + "/api/tags", {}
    if provider == "ollama" and not is_hosted():
        return ollama_base_url(config.get("generator") or {}) + "/api/tags", {}
    raise HTTPException(400, "Model discovery is unavailable for this provider.")


def _model_option(provider: str, row: dict) -> dict | None:
    identifier = row.get("id") if provider in {"openai", "anthropic"} else row.get("model") or row.get("name")
    if not isinstance(identifier, str) or not MODEL_ID.fullmatch(identifier):
        return None
    vision = None
    name = identifier
    if provider == "openai":
        # Fine-tuned IDs include the base model before the organization/suffix.
        base = identifier.split(":")[1] if identifier.startswith("ft:") else identifier
        if not re.match(r"^(?:gpt-|chatgpt-|chat-|o[1-9]\d*(?:-|$))", base) or _OPENAI_SPECIALIZED.search(base):
            return None
    elif provider == "anthropic":
        name = row.get("display_name") or identifier
        caps = row.get("capabilities")
        if isinstance(caps, dict) and isinstance(caps.get("image_input"), dict):
            vision = caps["image_input"].get("supported")
    else:
        caps = row.get("capabilities")
        if isinstance(caps, list):
            if "completion" not in caps:
                return None
            vision = "vision" in caps
        else:
            # Older local servers report the model architecture but omit capabilities.
            details = row.get("details")
            family = details.get("family") if isinstance(details, dict) else None
            if family in ("bert", "nomic-bert") or "embed" in identifier.lower() or "rerank" in identifier.lower():
                return None
    option = {"id": identifier, "name": name[:200] if isinstance(name, str) else identifier}
    if isinstance(vision, bool):
        option["architecture"] = {"input_modalities": ["text", "image"] if vision else ["text"], "output_modalities": ["text"]}
    return option


async def _catalog_page(client: httpx.AsyncClient, url: str, params: dict, headers: dict) -> dict:
    async with client.stream("GET", url, params=params, headers=headers) as response:
        if response.status_code in {401, 403}:
            raise HTTPException(403, "The provider denied access to its model list.")
        if response.status_code == 429:
            raise HTTPException(429, "The provider's model list is busy. Try again shortly.")
        response.raise_for_status()
        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > _MAX_PAGE_BYTES:
                raise ValueError("Model list exceeds size limit")
            body.extend(chunk)
    page = json.loads(body)
    if not isinstance(page, dict):
        raise ValueError("Invalid model list")
    return page


async def list_models(request: Request, config: dict) -> dict:
    provider = request.headers.get("X-LLM-Provider", "").strip()
    url, headers = _catalog_request(provider, request.headers.get("X-LLM-Key", "").strip(), config)
    params = {"limit": "200"} if provider == "anthropic" else {}
    field = "data" if provider in {"openai", "anthropic"} else "models"
    models = {}
    try:
        async with asyncio.timeout(10), httpx.AsyncClient(follow_redirects=False, trust_env=False, timeout=6) as client:
            for _ in range(5):
                page = await _catalog_page(client, url, params, headers)
                rows = page.get(field)
                if not isinstance(rows, list):
                    raise ValueError("Invalid model list")
                for row in rows:
                    option = _model_option(provider, row) if isinstance(row, dict) else None
                    if option:
                        models[option["id"]] = option
                    if len(models) >= _MAX_MODELS:
                        break
                if provider != "anthropic" or not page.get("has_more") or len(models) >= _MAX_MODELS:
                    break
                cursor = page.get("last_id")
                if not isinstance(cursor, str) or not MODEL_ID.fullmatch(cursor) or cursor == params.get("after_id"):
                    raise ValueError("Invalid model list cursor")
                params["after_id"] = cursor
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, RecursionError, TimeoutError):
        raise HTTPException(502, "Could not load models from the provider.") from None
    return {"models": list(models.values())}
