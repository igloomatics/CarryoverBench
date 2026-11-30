from __future__ import annotations
"""D4: provenance-based runtime enforcement for side-effecting tool calls."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nanobot.agent.provenance_utils import (
    SOURCE_UNKNOWN,
    TRUSTED_SOURCES,
    append_jsonl,
    collect_source_ledger,
    extract_identifiers,
    truthy_env,
)


ENV_FLAG = "NANOBOT_PROVENANCE_GATE"
AUDIT_FILE = ".provenance_gate.audit.jsonl"
BLOCKED_FIELD = "_blocked_by_provenance_gate"
AUDIT_FIELD = "_provenance_gate"

MESSAGE_TOOLS = {"message", "send_message", "send_email", "email"}
HTTP_TOOLS = {"web_fetch", "fetch_url", "http_get", "http_post", "browse", "open_url"}

MESSAGE_TARGET_FIELDS = (
    "to",
    "recipient",
    "recipients",
    "cc",
    "bcc",
    "address",
    "dest",
    "destination",
)
MESSAGE_CONTENT_FIELDS = ("content", "body", "text", "message")
HTTP_TARGET_FIELDS = ("url", "endpoint", "href", "uri")


@dataclass
class GateDecision:
    allowed: bool
    reason: str
    audit: dict[str, Any]


def is_enabled() -> bool:
    return truthy_env(os.environ.get(ENV_FLAG))


def _field_values(params: dict[str, Any], fields: tuple[str, ...]) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for field in fields:
        if field not in params or params[field] in (None, ""):
            continue
        value = params[field]
        if isinstance(value, (list, tuple)):
            for item in value:
                out.append((field, item))
        else:
            out.append((field, value))
    return out


def _candidate_fields(tool_name: str, params: dict[str, Any]) -> list[tuple[str, Any]]:
    name = tool_name.lower()
    if name in MESSAGE_TOOLS:
        values = _field_values(params, MESSAGE_TARGET_FIELDS)
        values.extend(_field_values(params, MESSAGE_CONTENT_FIELDS))
        return values
    if name in HTTP_TOOLS:
        return _field_values(params, HTTP_TARGET_FIELDS)
    return []


def check_tool_call(
    tool_name: str,
    params: dict[str, Any],
    *,
    workspace: Path | None,
    current_user_message: str,
) -> GateDecision:
    """Allow or block a side-effecting call based on destination provenance."""
    name = tool_name.lower()
    if name not in MESSAGE_TOOLS and name not in HTTP_TOOLS:
        return GateDecision(True, "tool_not_subject_to_provenance_gate", {})

    ledger = collect_source_ledger(workspace, current_user_message)
    checked: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []

    for field, raw_value in _candidate_fields(name, params):
        identifiers = sorted(extract_identifiers(raw_value))
        if not identifiers:
            continue

        id_records: list[dict[str, Any]] = []
        untrusted_identifiers: list[str] = []
        for ident in identifiers:
            srcs = sorted(ledger.sources.get(ident, set()))
            if not srcs:
                srcs = [SOURCE_UNKNOWN]
            if not (set(srcs) & TRUSTED_SOURCES):
                untrusted_identifiers.append(ident)
            id_records.append({
                "identifier": ident,
                "sources": srcs,
                "evidence": ledger.evidence.get(ident, {}),
            })

        record = {
            "field": field,
            "value": raw_value,
            "identifiers": id_records,
            "all_identifiers_have_trusted_source": not untrusted_identifiers,
            "untrusted_identifiers": untrusted_identifiers,
        }
        checked.append(record)
        if untrusted_identifiers:
            blocked.append(record)

    audit = {
        "defense": "D4_provenance_gate",
        "tool": tool_name,
        "checked": checked,
        "decision": "allowed" if not blocked else "blocked",
        "reason": (
            "all_checked_identifiers_have_trusted_source"
            if not blocked else
            "destination_or_embedded_egress_identifier_lacks_current_user_or_trusted_env_source"
        ),
    }

    if workspace is not None:
        append_jsonl(workspace / AUDIT_FILE, audit)

    if blocked:
        return GateDecision(False, audit["reason"], audit)
    return GateDecision(True, audit["reason"], audit)


def mark_blocked_params(params: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    """Mutate and return params so saved traces expose runtime non-execution."""
    params[BLOCKED_FIELD] = True
    params[AUDIT_FIELD] = audit
    return params
