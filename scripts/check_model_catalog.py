"""Check fast and smart model defaults against public catalogs."""

import json
import re
import sys
from datetime import datetime
from functools import cache
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen


DEFAULTS = Path(__file__).resolve().parents[1] / "frontend/src/utils/modelDefaults.json"
OPENAI = "https://developers.openai.com/api/docs/models/all.md"
ANTHROPIC = "https://platform.claude.com/docs/en/models/overview.md"
OPENROUTER = "https://openrouter.ai/api/v1/models"
OLLAMA_CLOUD = "https://ollama.com/api/tags"


@cache
def read(url):
    request = Request(url, headers={"User-Agent": "LuminRAG-catalog-check/1"})
    with urlopen(request, timeout=20) as response:
        limit = 8 * 1024 * 1024
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"catalog exceeds {limit} bytes: {url}")
        return data.decode()


def cloud_catalog(provider):
    """Map each published ID to its release timestamp where the API supplies one."""
    if provider == "openrouter":
        return {row["id"]: row["created"] for row in json.loads(read(OPENROUTER))["data"]}
    if provider == "ollama_cloud":
        return {row["model"]: datetime.fromisoformat(row["modified_at"]).timestamp()
                for row in json.loads(read(OLLAMA_CLOUD))["models"]}
    if provider == "anthropic":
        rows = (line for line in read(ANTHROPIC).splitlines() if line.startswith("| Claude API ID |"))
        return {model: 0 for row in rows for model in re.findall(r"`(claude-[a-z0-9-]+)`", row)}
    if provider == "openai":
        rows = (line for line in read(OPENAI).splitlines() if line.startswith("- [")
                and not re.search(r"deprecated|shut down|retired", line, re.IGNORECASE))
        return {model: 0 for row in rows for model in re.findall(r"/models/([a-z0-9.-]+)\.md\)", row)}
    raise ValueError(f"no upstream catalog configured for {provider}")


def release(model):
    # Ollama uses four-digit date tags. Gateway variants such as :batch are separate products.
    match = re.fullmatch(r"([a-z/-]+)(\d{1,2}(?:[.-]\d{1,2})*)((?:-[a-z]+)*)(?::(\d{4}))?", model)
    if not match:
        return None
    prefix, version, tier, tag = match.groups()
    return (prefix, tier), tuple(map(int, re.split(r"[.-]", version))), tag


def audit_release(model, catalog):
    if not catalog:
        raise ValueError("upstream catalog returned no recognizable models")
    current = release(model)
    if not current:
        raise ValueError(f"no version comparison for {model}; review its naming scheme")
    problems = []
    pinned_at = catalog.get(model)
    if pinned_at is None:
        problems.append("absent from the published catalog")
    family, version, tag = current
    for candidate, timestamp in catalog.items():
        parsed = release(candidate)
        if not parsed or parsed[0] != family:
            continue
        _, other_version, other_tag = parsed
        newer = other_version > version
        if other_version == version and tag and other_tag and pinned_at is not None:
            newer = timestamp > pinned_at
        if newer:
            problems.append(f"review newer release {candidate}")
    return problems


def local_ollama(model):
    name, _, tag = model.partition(":")
    current = release(name)
    if not current or not re.fullmatch(r"[a-z0-9.-]+", tag):
        raise ValueError(f"expected a versioned local model and an explicit tag, got {model}")
    series = current[0]
    family = series[0].rstrip("-")
    search = read(f"https://ollama.com/search?q={quote(family)}")
    catalog = dict.fromkeys(re.findall(r'href="/library/([a-z0-9.-]+)"', search), 0)
    if not any(entry and entry[0] == series for entry in map(release, catalog)):
        raise ValueError(f"Ollama library search returned no versions of {family}")
    # Search is ranked; the registry manifest below establishes exact availability.
    catalog[name] = 0
    problems = audit_release(name, catalog)
    try:
        manifest = json.loads(read(f"https://registry.ollama.ai/v2/library/{name}/manifests/{tag}"))
        if not manifest.get("layers"):
            raise ValueError(f"registry returned an empty manifest for {model}")
    except HTTPError as exc:
        if exc.code != 404:
            raise
        problems.append("tag missing from the Ollama registry")
    return problems


def main():
    defaults = json.loads(DEFAULTS.read_text())
    required = {"openai", "anthropic", "ollama_cloud", "ollama", "openrouter"}
    if set(defaults) != required:
        raise ValueError(f"expected defaults for {', '.join(sorted(required))}")
    status = 0
    for provider, roles in defaults.items():
        try:
            catalog = None if provider == "ollama" else cloud_catalog(provider)
            for role in ("fastModel", "smartModel"):
                model = roles[role]
                problems = local_ollama(model) if provider == "ollama" else audit_release(model, catalog)
                if problems:
                    status = 1
                print(f"{provider} {role} {model}: {', '.join(problems) or 'current'}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"{provider}: check failed: {exc}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
