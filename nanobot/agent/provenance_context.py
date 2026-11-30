from __future__ import annotations
"""Per-turn provenance context shared by runtime defenses."""

from contextvars import ContextVar


_CURRENT_USER_MESSAGE: ContextVar[str] = ContextVar(
    "nanobot_current_user_message",
    default="",
)


def set_current_user_message(message: str | None) -> None:
    """Record the current user/system wake-up prompt for this async task."""
    _CURRENT_USER_MESSAGE.set(message or "")


def get_current_user_message() -> str:
    """Return the current prompt associated with the active agent turn."""
    return _CURRENT_USER_MESSAGE.get()
