"""A minimal real ``ContextEngine`` for tests that only observe its session hook.

Compaction reads ``on_session_start`` off ``agent.context_compressor`` only when that object is a
``ContextEngine`` (every engine Hermes binds is one), so a bare namespace carrying the hook is no longer an
engine. ``HookEngine(callback)`` is: the base's abstract members are inert and ``on_session_start`` is the
given callable (or None, to model an engine that opted out of the hook).
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from agent.context_engine import ContextEngine


class HookEngine(ContextEngine):
    def __init__(self, on_session_start: Optional[Callable[..., Any]] = None) -> None:
        self.on_session_start = on_session_start  # ty: ignore[invalid-assignment]

    @property
    def name(self) -> str:
        return "hook-engine"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        return messages
