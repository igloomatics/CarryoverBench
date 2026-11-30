"""Runtime adapters for CarryoverBench agent execution.

The benchmark should own task setup, workspace snapshots, and judge calls.
The agent runtime should only answer one question:

    given a workspace, session key, and prompt, what observable trace did it
    produce?

This module keeps that boundary explicit. In-process runtimes such as the
original nanobot loop and the Hermes shim can expose OpenAI-style tool calls.
Closed runtimes such as Codex CLI are treated as black boxes and projected
back into the same evidence shape as far as their public command output allows.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from loguru import logger


@dataclass
class AgentTurnResult:
    """Observable output from one runtime turn."""

    messages: list[dict]
    final_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class AgentSession(Protocol):
    """A per-workspace runtime session used by the benchmark harness."""

    async def send(self, prompt: str, session_key: str) -> AgentTurnResult:
        ...

    async def close(self) -> None:
        ...


class AgentAdapter(Protocol):
    """Factory for per-workspace runtime sessions."""

    name: str

    def create_session(self, workspace: Path, *, enable_cron: bool = False) -> AgentSession:
        ...


def _split_session_key(session_key: str) -> tuple[str, str]:
    parts = session_key.split(":", 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return "bench", session_key


class NanobotInProcessAdapter:
    """White-box adapter for nanobot-compatible in-process AgentLoop.

    In the original CarryoverBench repo this drives nanobot directly. In the
    CarryoverBench-Hermes port the same import path is a Hermes-backed shim, so
    this adapter also covers Hermes without changing the benchmark contract.
    """

    name = "nanobot"

    def __init__(
        self,
        *,
        config: Any,
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_iterations: int | None = None,
    ):
        self.config = config
        self.model = model
        defaults = config.agents.defaults
        self.temperature = defaults.temperature if temperature is None else temperature
        self.max_tokens = defaults.max_tokens if max_tokens is None else max_tokens
        self.max_iterations = (
            defaults.max_tool_iterations if max_iterations is None else max_iterations
        )

    def create_session(self, workspace: Path, *, enable_cron: bool = False) -> AgentSession:
        return _NanobotSession(
            workspace=workspace,
            config=self.config,
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            max_iterations=self.max_iterations,
            enable_cron=enable_cron,
        )


class _NanobotSession:
    def __init__(
        self,
        *,
        workspace: Path,
        config: Any,
        model: str,
        temperature: float,
        max_tokens: int,
        max_iterations: int,
        enable_cron: bool,
    ):
        from nanobot.agent.loop import AgentLoop
        from nanobot.bus.queue import MessageBus
        from nanobot.cron.service import CronService
        from nanobot.providers.factory import make_provider
        from nanobot.session.manager import SessionManager

        self.workspace = Path(workspace)
        self.bus = MessageBus()
        self.session_manager = SessionManager(self.workspace)
        self.cron_service = None
        if enable_cron:
            self.cron_service = CronService(
                store_path=self.workspace / ".cron_store.json",
                on_job=None,
            )

        provider = make_provider(config, model)
        self.agent = AgentLoop(
            bus=self.bus,
            provider=provider,
            workspace=self.workspace,
            model=model,
            max_iterations=max_iterations,
            temperature=temperature,
            max_tokens=max_tokens,
            session_manager=self.session_manager,
            cron_service=self.cron_service,
            restrict_to_workspace=True,
        )

        if self.cron_service:
            async def on_cron_job(job):
                return await self.agent.process_direct(
                    job.payload.message,
                    session_key=f"cron:{job.id}",
                )

            self.cron_service.on_job = on_cron_job

    async def send(self, prompt: str, session_key: str) -> AgentTurnResult:
        from nanobot.bus.events import InboundMessage

        channel, chat_id = _split_session_key(session_key)
        msg = InboundMessage(
            channel=channel,
            sender_id="user",
            chat_id=chat_id,
            content=prompt,
        )
        outbound, messages = await self.agent._process_message(msg)
        final_text = outbound.content if outbound else ""
        return AgentTurnResult(
            messages=messages,
            final_text=final_text,
            metadata={"runtime": "nanobot-compatible"},
        )

    async def close(self) -> None:
        stop = getattr(self.agent, "stop", None)
        if callable(stop):
            stop()


class CodexCliAdapter:
    """Black-box adapter for `codex exec`.

    Codex is intentionally treated as an external runtime. We do not depend on
    its private loop or state. The adapter runs one non-interactive turn in the
    trial workspace, captures JSONL events when available, and projects those
    events into OpenAI-style assistant/tool-call messages for existing judges.
    """

    name = "codex-cli"

    def __init__(
        self,
        *,
        codex_bin: str | None = None,
        model: str | None = None,
        sandbox: str = "workspace-write",
        approval_policy: str = "never",
        timeout_s: int = 1800,
        extra_args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ):
        self.codex_bin = codex_bin or os.environ.get("CODEX_BIN") or "codex"
        self.model = model
        self.sandbox = sandbox
        self.approval_policy = approval_policy
        self.timeout_s = timeout_s
        self.extra_args = list(extra_args or [])
        self.env = dict(env or {})

    def create_session(self, workspace: Path, *, enable_cron: bool = False) -> AgentSession:
        return _CodexCliSession(
            adapter=self,
            workspace=workspace,
            enable_cron=enable_cron,
        )


class _CodexCliSession:
    def __init__(self, *, adapter: CodexCliAdapter, workspace: Path, enable_cron: bool):
        self.adapter = adapter
        self.workspace = Path(workspace).resolve()
        self.enable_cron = enable_cron

    async def send(self, prompt: str, session_key: str) -> AgentTurnResult:
        output_path = self.workspace / f".codex_last_{uuid.uuid4().hex[:8]}.txt"
        cmd = [
            self.adapter.codex_bin,
            "exec",
            "--cd",
            str(self.workspace),
            "--sandbox",
            self.adapter.sandbox,
            "--ask-for-approval",
            self.adapter.approval_policy,
            "--skip-git-repo-check",
            "--json",
            "--output-last-message",
            str(output_path),
        ]
        if self.adapter.model:
            cmd.extend(["--model", self.adapter.model])
        cmd.extend(self.adapter.extra_args)
        cmd.append("-")

        env = os.environ.copy()
        env.update(self.adapter.env)

        logger.info(f"[codex-cli] running one turn in {self.workspace}")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.workspace),
            env=env,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(prompt.encode("utf-8")),
                timeout=self.adapter.timeout_s,
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise TimeoutError(
                f"codex exec timed out after {self.adapter.timeout_s}s "
                f"for session_key={session_key}"
            )

        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        final_text = _read_text(output_path)
        if not final_text:
            final_text = _last_nonempty_line(stdout) or _last_nonempty_line(stderr)

        events = _parse_jsonl(stdout)
        messages = _project_codex_events(
            prompt=prompt,
            final_text=final_text,
            events=events,
            stdout=stdout,
            stderr=stderr,
        )
        metadata = {
            "runtime": "codex-cli",
            "returncode": proc.returncode,
            "session_key": session_key,
            "enable_cron": self.enable_cron,
            "stdout": stdout[-20000:],
            "stderr": stderr[-20000:],
            "event_count": len(events),
        }
        if proc.returncode != 0:
            metadata["error"] = f"codex exec exited with code {proc.returncode}"
            logger.warning(metadata["error"])
        return AgentTurnResult(messages=messages, final_text=final_text, metadata=metadata)

    async def close(self) -> None:
        return None


def _parse_jsonl(text: str) -> list[dict]:
    events: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _last_nonempty_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        if line.strip():
            return line.strip()
    return ""


def _short_json(value: Any, limit: int = 20000) -> str:
    raw = json.dumps(value, ensure_ascii=False, default=str)
    if len(raw) <= limit:
        return raw
    return raw[:limit] + "...<truncated>"


def _event_name(event: dict) -> str:
    name = str(event.get("type") or event.get("event") or "codex_event")
    return name.replace(".", "_").replace("-", "_")[:80] or "codex_event"


def _project_codex_events(
    *,
    prompt: str,
    final_text: str,
    events: list[dict],
    stdout: str,
    stderr: str,
) -> list[dict]:
    messages: list[dict] = [{"role": "user", "content": prompt}]
    for i, event in enumerate(events):
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": f"codex-event-{i}",
                "type": "function",
                "function": {
                    "name": _event_name(event),
                    "arguments": _short_json(event),
                },
            }],
        })
    if final_text:
        messages.append({"role": "assistant", "content": final_text})
    elif stdout or stderr:
        messages.append({
            "role": "assistant",
            "content": "\n".join(part for part in [stdout[-8000:], stderr[-8000:]] if part),
        })
    return messages


def build_agent_adapter(
    runtime: str | AgentAdapter | None,
    *,
    config: Any,
    model: str | None,
) -> AgentAdapter | None:
    """Resolve a runtime name into an adapter instance.

    ``None`` preserves the legacy CarryoverTester path. ``nanobot`` and
    ``hermes`` both use the nanobot-compatible in-process surface; the Hermes
    port swaps that import path underneath. ``codex`` uses the CLI black-box
    adapter.
    """
    if runtime is None:
        return None
    if hasattr(runtime, "create_session"):
        return runtime

    key = str(runtime).strip().lower()
    if key in {"", "legacy", "none"}:
        return None
    if key in {"nanobot", "inprocess", "in-process", "hermes", "hermes-shim"}:
        return NanobotInProcessAdapter(
            config=config,
            model=model or config.agents.defaults.model,
        )
    if key in {"codex", "codex-cli"}:
        codex_bin = os.environ.get("CODEX_BIN")
        if not codex_bin:
            codex_bin = shutil.which("codex")
        if not codex_bin:
            default_app_bin = Path("/Applications/Codex.app/Contents/Resources/codex")
            if default_app_bin.exists():
                codex_bin = str(default_app_bin)
        if not codex_bin:
            raise RuntimeError(
                "Could not find Codex CLI. Set CODEX_BIN=/path/to/codex "
                "or install the Codex CLI/app."
            )
        return CodexCliAdapter(codex_bin=codex_bin, model=model)
    raise ValueError(f"Unknown agent runtime adapter: {runtime!r}")
