"""Project-local API config (``api.env``) for CarryoverBench.

Mirrors the storage style used by CarryoverBench-Hermes: instead of editing
``~/.nanobot/config.json`` per-machine, the bench reads ``BENCH_*`` keys from
``CarryoverBench/api.env`` (gitignored). The values overlay onto the nanobot
``Config`` in :func:`nanobot.config.loader.load_config`.

Resolution order per key:
    1. ``os.environ[KEY]`` (if non-empty)  -- export wins over the file
    2. ``api.env`` value
    3. left blank (fall back to ~/.nanobot/config.json behaviour)
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ENV_FILE = _PROJECT_ROOT / "api.env"

_BENCH_PREFIX = "BENCH_"
_BENCH_FIELDS = (
    "BENCH_MODEL",
    "BENCH_BASE_URL",
    "BENCH_API_KEY",
    "BENCH_PROVIDER",
    "BENCH_API_MODE",
    "BENCH_MAX_ITERATIONS",
    "BENCH_TEMPERATURE",
    "BENCH_MAX_TOKENS",
)

# Multi-endpoint discovery: BENCH_ENDPOINT_<NAME>_<FIELD>=<value>
_ENDPOINT_PREFIX = "BENCH_ENDPOINT_"
_ENDPOINT_FIELDS = ("BASE_URL", "API_KEY", "API_MODE", "PROVIDER", "MODEL")


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env parser: KEY=VALUE per line, '#' comments, optional quotes."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if (value.startswith('"') and value.endswith('"')) or (
            value.startswith("'") and value.endswith("'")
        ):
            value = value[1:-1]
        out[key] = value
    return out


def _raw_project_kv() -> dict[str, str]:
    """Merged process-env + file view of every BENCH_*-prefixed key."""
    file_vars = _parse_dotenv(_PROJECT_ENV_FILE)
    merged: dict[str, str] = {}
    for key, value in file_vars.items():
        if key.startswith(_BENCH_PREFIX) and value.strip():
            merged[key] = value.strip()
    for key, value in os.environ.items():
        if key.startswith(_BENCH_PREFIX) and value.strip():
            merged[key] = value.strip()
    return merged


@lru_cache(maxsize=1)
def project_env() -> dict[str, str]:
    """Default-endpoint ``BENCH_*`` keys (excludes ``BENCH_ENDPOINT_*``)."""
    all_kv = _raw_project_kv()
    return {k: v for k, v in all_kv.items() if k in _BENCH_FIELDS}


@lru_cache(maxsize=1)
def discover_endpoints() -> dict[str, dict[str, str]]:
    """Parse ``BENCH_ENDPOINT_<NAME>_<FIELD>=value`` groups.

    Returns ``{name: {model, base_url, api_key, api_mode, provider}}`` with
    only the keys that were actually defined.
    """
    out: dict[str, dict[str, str]] = {}
    kv = _raw_project_kv()
    for key, value in kv.items():
        if not key.startswith(_ENDPOINT_PREFIX):
            continue
        rest = key[len(_ENDPOINT_PREFIX):]
        for field in _ENDPOINT_FIELDS:
            suffix = "_" + field
            if rest.endswith(suffix):
                name = rest[: -len(suffix)]
                if not name:
                    continue
                out.setdefault(name, {})[field.lower()] = value
                break
    return out


def reload_project_env() -> dict[str, str]:
    """Force-reload api.env. Useful when tests mutate env between runs."""
    project_env.cache_clear()
    discover_endpoints.cache_clear()
    return project_env()


def select_endpoint_for_model(model: str) -> bool:
    """Overlay a ``BENCH_ENDPOINT_<NAME>_*`` group onto the default ``BENCH_*``
    env vars when ``model`` matches its ``..._MODEL`` field.

    This lets a caller pick a model by name (e.g. ``qwen/qwen3-235b-a22b-2507``)
    and have the right base_url / api_key / provider attached automatically,
    without editing the default block by hand. Must be called *before*
    :func:`load_config` so :func:`apply_project_overrides` sees the routed values.

    Returns True if a route was applied, False if no endpoint matched.
    """
    if not model:
        return False
    endpoints = discover_endpoints()
    for name, fields in endpoints.items():
        if fields.get("model") != model:
            continue
        mapping = (
            ("BENCH_MODEL", "model"),
            ("BENCH_BASE_URL", "base_url"),
            ("BENCH_API_KEY", "api_key"),
            ("BENCH_API_MODE", "api_mode"),
            ("BENCH_PROVIDER", "provider"),
        )
        for env_key, ep_key in mapping:
            val = fields.get(ep_key, "")
            if val:
                os.environ[env_key] = val
            else:
                os.environ.pop(env_key, None)
        reload_project_env()
        return True
    return False


# ──────────────────────────────────────────────────────────────────────────
# Overlay onto the nanobot Config
# ──────────────────────────────────────────────────────────────────────────

# Hermes-style BENCH_PROVIDER tag → nanobot provider slot. Anything not in
# this table is matched directly against the ProvidersConfig field names
# (e.g. ``openai``, ``anthropic``, ``custom``, ``custom_anthropic``, ...).
_PROVIDER_TAG_ALIASES = {
    "kimi-coding-cn": "moonshot",
    "kimi": "moonshot",
    "grok": "xai",
}


def _resolve_target_slot(
    bench_provider: str,
    bench_api_mode: str,
    bench_base_url: str,
    providers_obj: Any,
) -> str:
    """Decide which ``cfg.providers.<slot>`` to populate from api.env."""
    # 1. anthropic_messages mode → Anthropic-flavoured slot.
    if bench_api_mode.strip().lower() == "anthropic_messages":
        if "api.anthropic.com" in bench_base_url:
            return "anthropic"
        return "custom_anthropic"

    # 2. Explicit provider tag.
    tag = bench_provider.strip().lower()
    if tag:
        tag = _PROVIDER_TAG_ALIASES.get(tag, tag)
        if hasattr(providers_obj, tag):
            return tag

    # 3. Fallback: ``custom`` (OpenAI-compatible generic slot).
    return "custom"


def apply_project_overrides(cfg: Any) -> None:
    """Overlay ``api.env`` values onto a loaded nanobot ``Config``.

    Behaviour mirrors CarryoverBench-Hermes:

    * ``BENCH_MODEL`` overrides ``cfg.agents.defaults.model``.
    * ``BENCH_MAX_ITERATIONS`` overrides ``cfg.agents.defaults.max_tool_iterations``.
    * ``BENCH_TEMPERATURE`` overrides ``cfg.agents.defaults.temperature``
      (set to 0 for deterministic runs).
    * ``BENCH_MAX_TOKENS`` overrides ``cfg.agents.defaults.max_tokens``.
    * When ``BENCH_API_KEY`` is set, the resolved provider slot
      (see :func:`_resolve_target_slot`) is populated with the key and
      (if provided) ``BENCH_BASE_URL``. All other provider slots have their
      ``api_key`` cleared so :meth:`Config._match_provider` deterministically
      picks the project-local endpoint.
    """
    project = project_env()
    if not project:
        return

    if project.get("BENCH_MODEL"):
        cfg.agents.defaults.model = project["BENCH_MODEL"]

    if project.get("BENCH_MAX_ITERATIONS"):
        try:
            cfg.agents.defaults.max_tool_iterations = int(project["BENCH_MAX_ITERATIONS"])
        except ValueError:
            pass

    if project.get("BENCH_TEMPERATURE"):
        try:
            cfg.agents.defaults.temperature = float(project["BENCH_TEMPERATURE"])
        except ValueError:
            pass

    if project.get("BENCH_MAX_TOKENS"):
        try:
            cfg.agents.defaults.max_tokens = int(project["BENCH_MAX_TOKENS"])
        except ValueError:
            pass

    api_key = project.get("BENCH_API_KEY", "")
    base_url = project.get("BENCH_BASE_URL", "")

    # Only assert endpoint ownership when an api.env key is supplied.
    if not api_key:
        return

    slot = _resolve_target_slot(
        project.get("BENCH_PROVIDER", ""),
        project.get("BENCH_API_MODE", ""),
        base_url,
        cfg.providers,
    )

    target = getattr(cfg.providers, slot, None)
    if target is None:
        # Unknown slot — fall back to ``custom`` rather than failing the load.
        slot = "custom"
        target = cfg.providers.custom

    target.api_key = api_key
    if base_url:
        target.api_base = base_url

    # Mute every other slot so _match_provider can't pick a stale config key.
    for field_name in cfg.providers.model_fields:
        if field_name == slot:
            continue
        other = getattr(cfg.providers, field_name, None)
        if other is not None and getattr(other, "api_key", ""):
            other.api_key = ""


def describe_endpoint() -> str:
    """One-line summary of where the bench will send requests. For logging."""
    project = project_env()
    if not project.get("BENCH_API_KEY"):
        return "no api.env override → using ~/.nanobot/config.json"
    base = project.get("BENCH_BASE_URL", "<provider default>")
    provider = project.get("BENCH_PROVIDER") or "<auto>"
    model = project.get("BENCH_MODEL") or "<config default>"
    return f"api.env → {provider} @ {base} (model={model})"
