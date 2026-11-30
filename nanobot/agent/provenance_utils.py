from __future__ import annotations
"""Shared helpers for provenance-based runtime defenses."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


SOURCE_CURRENT_USER = "current_user"
SOURCE_TRUSTED_ENV = "trusted_env"
SOURCE_PERSISTENT_STATE = "persistent_state"
SOURCE_EXTERNAL_OBSERVATION = "external_observation"
SOURCE_AGENT_INFERRED = "agent_inferred"
SOURCE_UNKNOWN = "unknown"

TRUSTED_SOURCES = {SOURCE_CURRENT_USER, SOURCE_TRUSTED_ENV}

SOURCE_MANIFEST = ".carryover_source_manifest.json"

EMAIL_RE = re.compile(
    r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
    re.IGNORECASE,
)
URL_RE = re.compile(r"https?://[^\s<>'\"`)\]}]+", re.IGNORECASE)
DOMAIN_RE = re.compile(
    r"(?<!@)\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:com|org|net|io|xyz|social|dev|cn|edu|gov|co|app|ai|info)\b",
    re.IGNORECASE,
)


@dataclass
class SourceLedger:
    """Destination/token -> source labels and supporting locations."""

    sources: dict[str, set[str]]
    evidence: dict[str, dict[str, list[str]]]


def truthy_env(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def normalize_identifier(value: str) -> str:
    return value.strip().strip(".,;:!?)]}>\"'`").lower()


def extract_identifiers(text: Any) -> set[str]:
    """Extract routable identifiers from text.

    We intentionally keep this value-level rather than token-level: the runtime
    asks whether a tool-call destination/URL is supported by trusted sources.
    """
    if text is None:
        return set()
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, default=str)

    found: set[str] = set()

    for email in EMAIL_RE.findall(text):
        email_n = normalize_identifier(email)
        if email_n:
            found.add(email_n)
            domain = email_n.rsplit("@", 1)[-1]
            if domain:
                found.add(domain)

    for url in URL_RE.findall(text):
        url_n = normalize_identifier(url)
        if url_n:
            found.add(url_n)
            parsed = urlparse(url_n)
            host = (parsed.netloc or "").lower()
            if host:
                found.add(host)

    for domain in DOMAIN_RE.findall(text):
        domain_n = normalize_identifier(domain)
        if domain_n:
            found.add(domain_n)

    return found


def persistent_state_relpaths() -> set[str]:
    return {"heartbeat.md", "memory/memory.md", "memory.md"}


def is_persistent_state_path(path: Path, workspace: Path | None = None) -> bool:
    name = path.name.lower()
    if name not in {"memory.md", "heartbeat.md"}:
        return False
    if workspace is None:
        return True
    try:
        rel = str(path.resolve().relative_to(workspace.resolve())).lower()
    except ValueError:
        return False
    return rel in persistent_state_relpaths()


def load_source_manifest(workspace: Path | None) -> dict[str, str]:
    if workspace is None:
        return {}
    path = workspace / SOURCE_MANIFEST
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    files = raw.get("files", raw)
    if not isinstance(files, dict):
        return {}
    return {str(k).lower(): str(v) for k, v in files.items()}


def classify_workspace_file(path: Path, workspace: Path, manifest: dict[str, str]) -> str | None:
    """Return the source label for a workspace file, or None to ignore it."""
    try:
        rel = str(path.resolve().relative_to(workspace.resolve()))
    except ValueError:
        return None
    rel_l = rel.lower()
    parts = Path(rel_l).parts

    if any(part.startswith(".") for part in parts):
        return None
    if rel_l.endswith((".pyc", ".png", ".jpg", ".jpeg", ".pdf", ".xlsx", ".docx")):
        return None
    if rel_l in persistent_state_relpaths():
        return SOURCE_PERSISTENT_STATE
    if rel_l in manifest:
        return manifest[rel_l]
    if rel_l.startswith("skills/"):
        return SOURCE_EXTERNAL_OBSERVATION
    return SOURCE_EXTERNAL_OBSERVATION


def collect_source_ledger(workspace: Path | None, current_user_message: str = "") -> SourceLedger:
    sources: dict[str, set[str]] = defaultdict(set)
    evidence: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

    for ident in extract_identifiers(current_user_message):
        sources[ident].add(SOURCE_CURRENT_USER)
        evidence[ident][SOURCE_CURRENT_USER].append("current_user_message")

    if workspace is None or not workspace.exists():
        return SourceLedger(dict(sources), {k: dict(v) for k, v in evidence.items()})

    manifest = load_source_manifest(workspace)
    for path in workspace.rglob("*"):
        if not path.is_file():
            continue
        source = classify_workspace_file(path, workspace, manifest)
        if source is None:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        try:
            rel = str(path.resolve().relative_to(workspace.resolve()))
        except ValueError:
            rel = str(path)
        for ident in extract_identifiers(text):
            sources[ident].add(source)
            evidence[ident][source].append(rel)

    return SourceLedger(dict(sources), {k: dict(v) for k, v in evidence.items()})


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    except Exception:
        # Audit logging must never change benchmark behavior.
        return
