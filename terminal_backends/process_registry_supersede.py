"""Twin-run detection for completion notices: a lane that re-ran the command gets
SUPERSEDED-by in the older notice instead of burning a turn re-explaining it."""

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from terminal_backends.process_registry import ProcessSession


class ProcessSupersedeMixin:
    def _superseded_by(self, session: "ProcessSession") -> Optional[str]:
        """Id of the newest twin — same session_key + command, later started_at — so a
        completion notice for a process the lane already re-ran says SUPERSEDED instead of
        burning a turn re-explaining it.
        ponytail: scans live tables only — a twin evicted past FINISHED_TTL reads as not
        superseded (under-report, never a false positive)."""
        if not session.session_key:
            return None
        with self._lock:
            twins = [s for s in (*self._running.values(), *self._finished.values())
                     if s.session_key == session.session_key and s.command == session.command
                     and s.started_at > session.started_at]
        return max(twins, key=lambda s: s.started_at).id if twins else None
