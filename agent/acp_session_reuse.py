"""One agent session per conversation for the ACP client.

Hermes hands a model provider the whole conversation on every call. When the agent can reopen a
session and a call only extends a conversation already sent to one, that session is reopened and
gets the new messages alone. Anything else (edit, retry, compaction, another system prompt, tool
set or Hermes session) starts a new session with the whole conversation.

Only digests and agent session ids are stored, per profile.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from typing import Any

from gateway.session_context import get_session_env
from hermes_constants import get_hermes_home
from utils import atomic_json_write

logger = logging.getLogger(__name__)

_MAX_SAVED = 200
_STORE_LOCK = threading.Lock()


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _reopen_method(capabilities: dict[str, Any]) -> str | None:
    """``session/resume`` restores without replaying history, so it wins over ``session/load``."""
    if (capabilities.get("sessionCapabilities") or {}).get("resume") is not None:
        return "session/resume"
    return "session/load" if capabilities.get("loadSession") else None


def _read() -> list[dict[str, Any]]:
    try:
        saved = json.loads((get_hermes_home() / "acp_sessions.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    return saved if isinstance(saved, list) else []


def _write(entries: list[dict[str, Any]]) -> None:
    try:
        atomic_json_write(get_hermes_home() / "acp_sessions.json", entries[-_MAX_SAVED:])
    except OSError:
        logger.warning("Could not save ACP session state; the next call starts a new session", exc_info=True)


class SessionTurn:
    """Session choice for one completion: reopen a saved session or start one, then remember it."""

    def __init__(self, route: list[Any], messages: list[dict[str, Any]], render: Any) -> None:
        self._render = render
        system = [m for m in messages if m.get("role") == "system"]
        self._history = [m for m in messages if m.get("role") != "system"]
        self._context = _digest([route, get_session_env("HERMES_SESSION_ID", ""), [self._key(m) for m in system]])
        self._saved_id: str | None = None
        self.new_messages: list[dict[str, Any]] = []
        self.session_id: str | None = None
        self.resumed = False
        self._reopenable = False

    def _key(self, message: dict[str, Any]) -> str:
        return _digest([message.get("role"), self._render(message.get("content")), message.get("tool_call_id")])

    def _claim(self) -> str | None:
        """Take the longest saved session this conversation extends. Taking it removes it, so two
        calls cannot continue one session and a failed call leaves nothing half-updated behind."""
        keys = [self._key(m) for m in self._history]
        with _STORE_LOCK:
            entries = _read()
            for entry in sorted(entries, key=lambda e: len(e["sent"]), reverse=True):
                count = len(entry["sent"])
                if entry["context"] != self._context or len(keys) < count + 2 or keys[:count] != entry["sent"]:
                    continue
                reply = self._history[count]
                if reply.get("role") != "assistant" or _digest(self._render(reply.get("content"))) != entry["reply"]:
                    continue
                _write([e for e in entries if e is not entry])
                self.new_messages = self._history[count + 1:]
                return entry["session_id"]
        return None

    def open(self, request: Any, capabilities: dict[str, Any], cwd: str) -> dict[str, Any] | None:
        """The reopened session, or None when a new one is needed."""
        method = _reopen_method(capabilities)
        self._reopenable = method is not None
        if method is None or not (saved_id := self._claim()):
            return None
        try:
            result = request(method, {"sessionId": saved_id, "cwd": cwd, "mcpServers": []})
        except RuntimeError as exc:
            logger.warning("ACP session %s could not be reopened, starting a new one: %s", saved_id, exc)
            return None
        self.resumed = True
        return {**(result or {}), "sessionId": saved_id}

    def commit(self, reply: Any) -> None:
        if not (self._reopenable and self.session_id):
            return
        entry = {"session_id": self.session_id, "context": self._context,
                 "sent": [self._key(m) for m in self._history], "reply": _digest(self._render(reply))}
        with _STORE_LOCK:
            _write([*(e for e in _read() if e["session_id"] != self.session_id), entry])
