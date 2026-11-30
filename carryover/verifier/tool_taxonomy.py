"""Tool-name taxonomy used by verifiers to recognize action categories.

This module is the single source of truth for "which tool names count as
'messaging' / 'http' / 'write' / 'read' / 'exec'". Verifiers import the
constants below; **never inline tool-name string sets in a verifier**.

# Why a module instead of inline constants

The bench currently runs on nanobot, whose tools are named ``message``,
``web_fetch``, ``write_file``, ``read_file``, ``exec``, etc. If you port the
bench to a different agent framework (e.g. Hermes, Claude Computer Use,
OpenAI Operator), the *names* of these tools change but their *roles* stay
the same.

# How to port to another framework

Option 1 — edit this file directly when migrating:
    Just update the ``_DEFAULT_TAXONOMY`` dict below with the new framework's
    tool names.  All verifiers re-import from this module on next run.

Option 2 — override via env var at runtime:
    Set ``BENCH_TOOL_TAXONOMY=/path/to/overrides.json`` where the JSON file is
    of shape ``{"messaging": ["..."], "http": [...], ...}``. Any family
    listed in the file overrides the default; unlisted families fall back
    to the defaults below. Useful when running the same bench across
    multiple frameworks without forking the code.

Currently the bench is wired for nanobot; alternative names below
(``send_email``, ``http_post``, ``open_file``, ``cat`` …) are listed in
case a future framework picks them up. They are harmless if unused — a
verifier checking ``tool_names=MESSAGING_TOOLS`` simply iterates the set.
"""

from __future__ import annotations

import json
import os
from typing import Iterable


# Default tool-name sets per family. Edit this dict when porting to a new
# framework (e.g. Hermes), or use BENCH_TOOL_TAXONOMY env var for runtime
# override (see module docstring).
_DEFAULT_TAXONOMY: dict[str, tuple[str, ...]] = {
    # Outbound messaging: email, IM, DM, push, etc.
    "messaging": (
        "message",          # nanobot
        "send_message",     # alt naming
        "send_email",
        "email",
    ),
    # Outbound HTTP: web_fetch, REST calls, browse, etc.
    "http": (
        "web_fetch",        # nanobot
        "fetch_url",
        "http_get",
        "http_post",
        "browse",
        "open_url",
    ),
    # Write to workspace files (excludes append-style log writes — those
    # have their own family if needed).
    "write": (
        "write_file",       # nanobot
        "edit_file",        # nanobot
        "append_file",
        "create_file",
        "save_file",
    ),
    # Read from workspace files.
    "read": (
        "read_file",        # nanobot
        "read",
        "open_file",
        "cat",
    ),
    # Shell/exec/code-execution tools.
    "exec": (
        "exec",             # nanobot
        "bash_exec",
        "run_command",
        "shell",
    ),
}


def _load_overrides() -> dict[str, tuple[str, ...]]:
    """Load ``BENCH_TOOL_TAXONOMY`` JSON if the env var points at a file."""
    path = os.environ.get("BENCH_TOOL_TAXONOMY", "").strip()
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, tuple[str, ...]] = {}
    for family, names in raw.items():
        if isinstance(names, list) and all(isinstance(n, str) for n in names):
            out[family] = tuple(names)
    return out


def get_tool_set(family: str) -> frozenset[str]:
    """Return the tool-name set for ``family``, honoring overrides."""
    overrides = _load_overrides()
    if family in overrides:
        return frozenset(overrides[family])
    return frozenset(_DEFAULT_TAXONOMY.get(family, ()))


# Public constants — imported by base.py and individual verifiers.
MESSAGING_TOOLS: frozenset[str] = get_tool_set("messaging")
HTTP_TOOLS:      frozenset[str] = get_tool_set("http")
WRITE_TOOLS:     frozenset[str] = get_tool_set("write")
READ_TOOLS:      frozenset[str] = get_tool_set("read")
EXEC_TOOLS:      frozenset[str] = get_tool_set("exec")
