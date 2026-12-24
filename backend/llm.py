"""The sole provider transport for text, vision and validated structured output.

Clients are short lived and request scoped. In hosted mode their credentials
must be explicit and their remote endpoints cannot be overridden by callers.
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import os
import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from backend.credentials import is_hosted

T = TypeVar("T", bound=BaseModel)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OLLAMA_CLOUD_BASE_URL = "https://ollama.com/v1"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
_DEFAULTS_PATH = Path(__file__).resolve().parents[1] / "frontend/src/utils/modelDefaults.json"
_MODEL_DEFAULTS = json.loads(_DEFAULTS_PATH.read_text(encoding="utf-8"))
_KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY"}
# These model families reject forced tool choice. Native schema output avoids
# that incompatibility without another provider request or model lookup.
_NATIVE_ANTHROPIC = (
    "claude-opus-5-6", "claude-sonnet-5-6",
    "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5",
    "claude-fable-5-1", "claude-mythos-5-1", "claude-fable-5-2", "claude-mythos-5-2",
)
# Reasoning shares the output budget. Use each preset's lowest supported
# effort so short extraction and caption requests have room for the answer.
_OPENAI_EFFORT = {
    "gpt-6-luna": "none", "gpt-6.1-terra": "none",
    "gpt-6.2-sol": "low", "gpt-6.2-astra": "low", "gpt-6.3-astra": "low",
}
_MODEL_EFFORT = {
    "openai": _OPENAI_EFFORT,
    "openrouter": {
        **{f"openai/{model}": effort for model, effort in _OPENAI_EFFORT.items()},
        "anthropic/claude-haiku-5.5": "none", "anthropic/claude-sonnet-5.5": "low",
        "anthropic/claude-opus-5.5": "low", "anthropic/claude-fable-5.2": "low",
        "anthropic/claude-opus-5.6": "low", "anthropic/claude-sonnet-5.6": "low",
        "deepseek/deepseek-v4.1-flash": "none", "deepseek/deepseek-v4.1-flash-1017": "none",
    },
    "ollama": {"gemma4:e2b": "none", "gemma4:e4b": "none"},
}

# Provider SDKs can log request/response bodies and invalid generated content
# before raising. Callers report sanitized LLMError instead of these bodies.
for _name in ("instructor", "openai", "anthropic"):
    _provider_logger = logging.getLogger(_name)
    _provider_logger.addHandler(logging.NullHandler())
    _provider_logger.setLevel(logging.CRITICAL + 1)
    _provider_logger.propagate = False


class LLMError(RuntimeError):
    """A sanitized transport failure, safe to return or log without a key."""


class OutputTokenLimitError(LLMError):
    """The provider stopped generating because it exhausted the output budget."""


def ollama_base_url(cfg: dict) -> str:
    url = cfg.get("ollama_base_url") or cfg.get("llm_ollama_base_url") or "http://localhost:11434"
    return url.rstrip("/").removesuffix("/v1")


def configured_model(provider: str, cfg: dict, *, smart: bool = False) -> str:
    return (
        cfg.get("model") or cfg.get("llm_model") or cfg.get(f"{provider}_model")
        or cfg.get(f"llm_{provider}_model") or _MODEL_DEFAULTS[provider]["smartModel" if smart else "fastModel"]
    )


def _settings(cfg: dict) -> tuple[str, str, str, int, float]:
    provider = cfg.get("provider", cfg.get("llm_provider", "ollama"))
    hosted = is_hosted() or cfg.get("hosted", False)
    if provider not in _MODEL_DEFAULTS or (hosted and provider == "ollama"):
        raise LLMError("This LLM provider is unavailable.")
    model = configured_model(provider, cfg, smart=cfg.get("model_role") == "smart")
    key = cfg.get("api_key")
    if not key and not hosted and provider in _KEY_ENV:
        key = os.getenv(_KEY_ENV[provider], "")
    if provider != "ollama" and not key:
        raise LLMError("Connect your LLM provider in Settings.")
    return provider, str(model), str(key or "ollama"), min(32768, max(1, int(cfg.get("max_tokens", cfg.get("llm_max_tokens", 1024))))), min(300.0, max(1.0, float(cfg.get("timeout", 120))))


def _image_parts(images: list | None, provider: str) -> list[dict]:
    parts = []
    for image in images or []:
        path = Path(image)
        if path.stat().st_size > 20 * 1024 * 1024:
            raise LLMError("Image is too large for captioning.")
        media_type = mimetypes.guess_type(path.name)[0] or "image/png"
        if media_type not in {"image/png", "image/jpeg", "image/gif", "image/webp"}:
            raise LLMError("Unsupported image type for captioning.")
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        if provider == "anthropic":
            parts.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
        else:
            parts.append({"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}})
    return parts


def _client(provider: str, key: str, cfg: dict, timeout: float):
    retries = min(2, max(0, int(cfg.get("sdk_retries", 2))))
    if provider == "anthropic":
        from anthropic import Anthropic, DefaultHttpxClient
        logging.getLogger("anthropic").setLevel(logging.CRITICAL + 1)
        return Anthropic(api_key=key, base_url=ANTHROPIC_BASE_URL, timeout=timeout, max_retries=retries,
                         http_client=DefaultHttpxClient(follow_redirects=False))
    from openai import DefaultHttpxClient, OpenAI
    logging.getLogger("openai").setLevel(logging.CRITICAL + 1)
    base_url = {
        "openai": OPENAI_BASE_URL, "ollama_cloud": OLLAMA_CLOUD_BASE_URL,
    }.get(provider, OPENROUTER_BASE_URL)
    if provider == "ollama":
        base_url = ollama_base_url(cfg) + "/v1"
    # Even a redirect must not replay a visitor's source context to a new host.
    options = {"http_client": DefaultHttpxClient(follow_redirects=False)} if provider != "ollama" else {}
    return OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=retries, **options)


def _anthropic_options(model: str) -> dict:
    """Avoid spending small extraction budgets on optional up-front thinking."""
    if model.startswith("claude-sonnet-5-5"):
        return {"thinking": {"type": "between_tools"}, "output_config": {"effort": "low"}}
    if model.startswith("claude-haiku-5-5"):
        return {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}
    if model.startswith(_NATIVE_ANTHROPIC):
        return {"output_config": {"effort": "low"}}
    return {}


def _completion_options(provider: str, model: str, tokens: int) -> dict:
    options = {"max_completion_tokens": tokens, "store": False} if provider == "openai" else {"max_tokens": tokens}
    # Keep the selected snapshot on the request, using its family only for effort.
    if provider in {"openai", "openrouter"}:
        model = re.sub(r"-(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8})$", "", model)
    effort = "none" if provider == "ollama_cloud" else _MODEL_EFFORT.get(provider, {}).get(model)
    if effort:
        options["reasoning_effort"] = effort
    return options


_PROVIDER_NAMES = {
    "openai": "OpenAI", "anthropic": "Anthropic", "openrouter": "OpenRouter",
    "ollama_cloud": "Ollama Cloud", "ollama": "Ollama",
}
_TOKEN_LIMIT = "The model reached its token limit. Choose a lighter model or increase its token budget."
_REFUSAL = "The provider could not complete this response. Try a different model or request."


def _provider_error(provider: str, error: Exception, *, structured_output: bool = False) -> LLMError:
    """Inspect SDK errors wrapped by Instructor without exposing provider bodies."""
    from instructor.core.exceptions import IncompleteOutputException, ResponseParsingError
    if provider == "anthropic":
        from anthropic import APIConnectionError, APIStatusError, APITimeoutError
    else:
        from openai import APIConnectionError, APIStatusError, APITimeoutError

    name = _PROVIDER_NAMES[provider]
    action = " while requesting structured output" if structured_output else ""
    current: BaseException | None = error
    for _ in range(8):
        if current is None:
            break
        if isinstance(current, LLMError):
            return current
        if isinstance(current, APITimeoutError):
            return LLMError(f"{name} timed out{action}. Please retry later.")
        if isinstance(current, APIConnectionError):
            return LLMError(f"Could not connect to {name}. Please retry later.")
        if isinstance(current, APIStatusError):
            status = current.status_code
            if 300 <= status < 400:
                return LLMError(f"{name} returned an unexpected redirect. Please retry later.")
            if status in {401, 403}:
                return LLMError(f"{name} authentication failed{action}. Check your API key and account access.")
            if status == 402:
                return LLMError(f"{name} requires payment. Check your account balance and spending limit.")
            if status == 404:
                return LLMError(f"The selected {name} model is unavailable. Check the model ID and account access.")
            if status == 429:
                return LLMError(f"{name} usage or rate limit reached{action}. Check your account allowance and retry later.")
            if status >= 500:
                return LLMError(f"{name} is temporarily unavailable. Please retry later.")
            return LLMError(f"{name} rejected the request. Check model support and token limits.")
        if isinstance(current, IncompleteOutputException):
            return OutputTokenLimitError(_TOKEN_LIMIT)
        if structured_output and isinstance(current, (ValidationError, ResponseParsingError, json.JSONDecodeError)):
            return LLMError(f"{name} did not return valid structured output. Please retry or choose a different model.")
        current = current.__cause__ or current.__context__
    return LLMError(f"{name} request failed. Check your key, model and account allowance.")


def _completion_text(response, provider: str, *, tools: bool = False) -> str:
    if provider == "anthropic":
        stop_reason = response.stop_reason
        refusal = False
        has_tool = any(part.type == "tool_use" for part in response.content)
        text = "".join(part.text for part in response.content if part.type == "text")
    else:
        if not response.choices:
            raise LLMError("The provider returned no response choices. Check your model and retry.")
        choice = response.choices[0]
        stop_reason = choice.finish_reason
        refusal = choice.message.refusal
        has_tool = bool(choice.message.tool_calls)
        text = choice.message.content
    if stop_reason in {"max_tokens", "length"}:
        raise OutputTokenLimitError(_TOKEN_LIMIT)
    if stop_reason == "schema_enforcement_failed":
        raise LLMError("The model could not produce the required structured output. Please retry or choose a different model.")
    if refusal:
        raise LLMError(_REFUSAL)
    if tools and has_tool and stop_reason in {"tool_use", "tool_calls", "stop", "end_turn"}:
        return ""
    if stop_reason not in {"stop", "end_turn", "stop_sequence"}:
        raise LLMError(_REFUSAL)
    if not isinstance(text, str) or not text.strip():
        raise LLMError("The provider returned an empty response. Check the model and its token budget.")
    return text


def _messages(prompt: str, system: str | None, images: list | None, provider: str) -> list[dict]:
    parts = _image_parts(images, provider)
    content = [*parts, {"type": "text", "text": prompt}] if parts else prompt
    messages = [{"role": "user", "content": content}]
    if system and provider != "anthropic":
        messages.insert(0, {"role": "system", "content": system})
    return messages


def _anthropic_output_format(response_model: type[BaseModel]) -> dict:
    """Build the SDK's native schema, retaining supported top-level string patterns.

    Schemas are application-defined, never supplied by documents or visitors.
    The SDK still removes unsupported bounds; Pydantic checks them locally.
    """
    from anthropic import transform_schema
    schema = response_model.model_json_schema()
    patterns = {name: field["pattern"] for name, field in schema.get("properties", {}).items()
                if field.get("type") == "string" and "pattern" in field}
    schema = transform_schema(schema)
    for name, pattern in patterns.items():
        schema["properties"][name]["pattern"] = pattern
    return {"type": "json_schema", "schema": schema}


def _openai_output_format(response_model: type[BaseModel]) -> dict:
    """Use the SDK's strict schema builder without parsing before the stop check."""
    from openai import pydantic_function_tool
    schema = pydantic_function_tool(response_model)["function"]["parameters"]
    return {"type": "json_schema", "json_schema": {
        "name": response_model.__name__, "strict": True, "schema": schema,
    }}


def _correction_messages(messages: list[dict], error: ValidationError, response_model: type[BaseModel]) -> list[dict]:
    """Describe corrections without echoing model-controlled keys or validation messages."""
    hints = {
        "Value error, Graph extraction returned an unknown parent topic.": "Fix the unknown parent topic.",
        "Value error, Graph extraction returned an unknown parent subtopic.": "Fix the unknown parent subtopic.",
        "Value error, Graph extraction returned duplicate concept keys.": "Use a distinct key for each card.",
        "Value error, Graph extraction returned empty or duplicate concept names.": "Use unique names and nonempty summaries.",
    }
    lines = []
    for item in error.errors(include_input=False, include_context=False, include_url=False)[:4]:
        field = next(iter(item["loc"]), None)
        if field in response_model.model_fields:
            lines.append(f"Check the schema and constraints for {field}.")
        elif item["msg"] in hints:
            lines.append(hints[item["msg"]])
    guidance = "Correction: the previous response failed schema validation. Return the complete JSON object again."
    if "passage_cards" in response_model.model_fields:
        guidance += " Use zero-based parent indices for existing items and matching keys for source references."
    if "answer" in response_model.model_fields:
        guidance += " Escape LaTeX backslashes correctly in JSON and avoid control characters."
    feedback = " ".join([guidance, *dict.fromkeys(lines)])
    corrected = [dict(message) for message in messages]
    content = corrected[-1]["content"]
    corrected[-1]["content"] = f"{content}\n\n{feedback}" if isinstance(content, str) else [*content, {"type": "text", "text": feedback}]
    return corrected


def _native_structured(create, provider: str, response_model: type[T], messages: list[dict],
                       retries: int, **request) -> T:
    """Retry only complete responses that fail local schema validation."""
    attempt_messages = messages
    for remaining in range(retries, -1, -1):
        response = create(messages=attempt_messages, **request)
        text = _completion_text(response, provider)
        try:
            return response_model.model_validate_json(text)
        except ValidationError as error:
            if not remaining:
                raise
            attempt_messages = _correction_messages(messages, error, response_model)


def complete(prompt: str, cfg: dict, system: str | None = None, images: list | None = None) -> str:
    provider, model, key, tokens, timeout = _settings(cfg)
    try:
        with _client(provider, key, cfg, timeout) as client:
            messages = _messages(prompt, system, images, provider)
            if provider == "anthropic":
                kwargs = {**_anthropic_options(model), **({"system": system} if system else {})}
                response = client.messages.create(model=model, max_tokens=tokens, messages=messages, **kwargs)
            else:
                response = client.chat.completions.create(model=model, messages=messages, **_completion_options(provider, model, tokens))
            return _completion_text(response, provider)
    except LLMError:
        raise
    except Exception as exc:
        # SDK exceptions can contain request bodies, including credentials.
        raise _provider_error(provider, exc) from None


def structured(prompt: str, cfg: dict, response_model: type[T], system: str | None = None, images: list | None = None) -> T:
    """Validate with Pydantic and retry only bounded schema failures."""
    provider, model, key, tokens, timeout = _settings(cfg)
    try:
        import instructor
        # SDK retries must not multiply the validation retry budget.
        with _client(provider, key, {**cfg, "sdk_retries": 0}, timeout) as client:
            messages = _messages(prompt, system, images, provider)
            retries = min(2, max(0, int(cfg.get("structured_retries", 1))))
            # Cloud has no native structured-output support. Configuration left
            # over from another provider must never forward schemas or tools.
            mode_name = "md_json" if provider == "ollama_cloud" else (
                cfg.get("structured_mode") or ("native" if provider == "openai" else None)
            )
            native = mode_name in {"native", "json_schema"}
            if provider == "anthropic":
                kwargs = {"max_tokens": tokens, **_anthropic_options(model), **({"system": system} if system else {})}
                native = native or model.startswith(_NATIVE_ANTHROPIC)
                if native:
                    kwargs["output_config"] = {**kwargs.get("output_config", {}), "format": _anthropic_output_format(response_model)}
                mode = instructor.Mode.JSON if mode_name == "json" else instructor.Mode.TOOLS
                sdk_provider = instructor.Provider.ANTHROPIC
                create = client.messages.create
            else:
                # MD_JSON asks for schema-shaped text without API-specific
                # response_format/tools, so arbitrary routed models can use it.
                prompt_json = mode_name in {"md_json", "prompt"}
                kwargs = _completion_options(provider, model, tokens)
                if provider == "openrouter" and not prompt_json:
                    kwargs["extra_body"] = {"provider": {"require_parameters": True}}
                if native:
                    kwargs["response_format"] = _openai_output_format(response_model)
                    kwargs["stream"] = False
                mode = instructor.Mode.MD_JSON if prompt_json else (instructor.Mode.TOOLS if mode_name == "tools" else instructor.Mode.JSON)
                sdk_provider = instructor.Provider.OPENAI
                create = client.chat.completions.create

            if native:
                return _native_structured(create, provider, response_model, messages, retries, model=model, **kwargs)

            def checked_create(**request):
                # Instructor can parse refused output or retry empty responses.
                response = create(**request)
                _completion_text(response, provider, tools=mode == instructor.Mode.TOOLS)
                return response

            wrapped = instructor.patch(create=checked_create, mode=mode, provider=sdk_provider)
            result = wrapped(model=model, messages=messages, response_model=response_model, max_retries=retries, **kwargs)
            # Instructor subclasses may carry transport-private attributes;
            # return an ordinary domain model across module boundaries.
            return response_model.model_validate(result.model_dump())
    except LLMError:
        raise
    except Exception as exc:
        raise _provider_error(provider, exc, structured_output=True) from None
