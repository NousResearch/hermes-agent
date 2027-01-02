"""What a detached session-hygiene summary shows the local (Desktop/TUI) viewers of its chat."""
from __future__ import annotations

import logging
import threading

from gateway.config import Platform

logger = logging.getLogger(__name__)


def publish_background_summary(authority, session_id: str, started_at: float | None) -> None:
    """Tell viewers since when (epoch seconds) a summary runs beside the chat's turns; ``None`` once it ended.

    ``authority.background_summaries`` keeps it for the snapshots: on the authority, not on the live session, as a
    viewer may close and reopen the chat meanwhile. It travels with the pending snapshot because viewers drop an
    idle chat's ``session.info`` that does not name the owner's epoch and generation."""
    if started_at is None:
        authority.background_summaries.pop(session_id, None)
    else:
        authority.background_summaries[session_id] = started_at
    if session_id in authority.sessions:
        from gateway.session_contract import SessionRef
        authority._publish_pending(SessionRef(authority.profile_id, session_id))


class HygieneViewerStatus:
    """The status of one detached summary.

    The compressor has no turn, so a compaction of minutes was invisible (#177891). While the turn waits for it,
    viewers get the ``compacting``/``compacted`` status a live turn's own compaction sends. Once the turn goes on
    (``release_turn``) that status is the live turn's again: a summary that may still commit is then shown by
    ``session.info``'s ``background_summary_started_at`` until its worker ends (#181225).

    The instance is the compressor's ``status_callback``, called from its worker thread; it never fails the worker.
    Only start and end are shown: a warning quotes the summary service's error."""

    def __init__(self, runner, source) -> None:
        self._runner, self._source = runner, source
        self._lock = threading.Lock()  # orders the worker's callback against the loop's release
        self._turn_waits = self._may_commit = True
        self._open = False  # viewers were shown ``compacting`` and not yet its end
        self._background = None  # the authority that shows this summary beside the chat's turns

    def __call__(self, kind: str, text: str) -> None:
        from agent.compaction.conversation_compression import compaction_status_kind
        kind = compaction_status_kind(kind, text)
        with self._lock:
            if (kind == "compacting" and self._turn_waits) or (kind == "compacted" and self._may_commit):
                self._open = kind == "compacting"
                self._publish(kind, text)

    def release_turn(self, started_at: float, fence) -> None:
        """The turn stopped waiting while the worker still runs. Its summary can still be adopted if the *fence*
        is watermark-bounded and nobody cancelled it before its commit; any other result is void, not worth showing."""
        may_commit = bool(getattr(fence, "commit_watermark_fenced", False)) and (
            fence.commit_in_flight or not fence.is_cancelled)
        with self._lock:
            self._turn_waits, self._may_commit = False, may_commit
            self._close("Context compaction continues in the background" if may_commit else "ready")
        if may_commit:
            self._show_background(started_at)

    def worker_ended(self, _future=None) -> None:
        """A commit announced its own ``compacted``; an attempt that ended without one sent nothing."""
        with self._lock:
            self._close("ready")
        self._show_background(None)

    def _close(self, text: str) -> None:
        if self._open:
            self._open = False
            self._publish("compacted", text)

    def _authority(self):
        from gateway.session_authorities import active_authority
        return active_authority(self._runner) if self._source.platform == Platform.LOCAL else None

    def _publish(self, kind: str, text: str) -> None:
        try:
            authority = self._authority()
            live = authority.sessions.get(self._source.chat_id) if authority is not None else None
            if live is not None:
                live.event_stream.publish(
                    self._source.chat_id, {"kind": kind, "text": str(text)}, event_type="status.update")
        except Exception:
            logger.debug("hygiene status to local viewer failed", exc_info=True)

    def _show_background(self, started_at: float | None) -> None:
        try:
            if started_at is not None:
                self._background = self._authority()
            if self._background is not None:
                publish_background_summary(self._background, self._source.chat_id, started_at)
        except Exception:
            logger.debug("background summary status to local viewer failed", exc_info=True)
