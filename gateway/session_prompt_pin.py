"""SessionStore prompt pins: the durable snapshot of the system-prompt inputs internal turns reuse.

Internal events (kanban wakes, delegation completions, startup resume) reuse the last human turn's
session-context bytes and channel prompt so the system prompt stays byte-stable; the routing entry
carries that snapshot so a gateway restart does not flip it (#125793).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional

from gateway.session_routing_state import SessionStoreHost
from session_rules.route_entries import PROMPT_PIN_VERSION, sanitize_prompt_pin


class SessionPromptPinMixin(SessionStoreHost):
    """Fenced read/write of ``SessionEntry.prompt_pin`` on the routing index."""

    def set_prompt_pin(
        self, session_key: str, pin: dict[str, Any], *, expected_session_id: Optional[str] = None,
    ) -> bool:
        """Persist effective prompt inputs without letting a stale turn cross a boundary.

        The candidate is durable before the in-memory entry is published. The expected session id
        is the turn's launch identity: a concurrent reset or resume makes this a no-op instead of
        writing the old conversation's system bytes onto the new one.
        """
        cleaned = sanitize_prompt_pin(pin)
        if cleaned is None:
            return False
        def _prepare(entry: Any):
            if expected_session_id is not None and entry.session_id != expected_session_id:
                return ("abort", None, None)
            if entry.prompt_pin == cleaned:
                return ("noop", None, None)
            return ("write", replace(entry, prompt_pin=cleaned).to_dict(), None)

        def _publish(current: Any, _state: Any) -> bool:
            if expected_session_id is not None and current.session_id != expected_session_id:
                return False
            current.prompt_pin = cleaned
            return True

        return self._persist_entry_candidate(session_key, _prepare, _publish)

    def get_prompt_pin(
        self, session_key: str, *, expected_session_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Return the prompt pin only while the route still owns the caller's session."""
        self._ensure_loaded()
        with self._lock:
            entry = self._entries.get(session_key)
            if entry is None:
                return None
            if expected_session_id is not None and entry.session_id != expected_session_id:
                return None
            return dict(entry.prompt_pin) if entry.prompt_pin else None
