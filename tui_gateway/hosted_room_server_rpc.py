"""In-process session adapter for the hosted room driver: the room worker uses the same
installed session handlers as every TUI/Desktop turn (no WebSocket transport), passing the
task proof as an in-process-only Python object that JSON clients cannot forge."""

from __future__ import annotations

import itertools
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from persistence.gateway.hosted_rooms import HostedTaskIdentity

_LockType = type(threading.Lock())


class HostedRoomSessionError(RuntimeError):
    """Raised when an in-process session operation is rejected."""

    def __init__(self, method: str, code: int, message: str) -> None:
        super().__init__(f"{method} failed: {message}")
        self.method = method
        self.code = code


class HostedRoomServerRPC:
    """Normalize the installed server handlers for :class:`HostedRoomRuntime`."""

    def __init__(self, server: ModuleType, *, db_path: Path | str | None = None, root: Path | None = None,
                 placement: str | None = None, progress_owner: str | None = None) -> None:
        self.server = server
        self._ids = itertools.count(1)
        # Event-bound files resolve from the room store, as on the gateway route; without the
        # store there is nothing to resolve them from, so the driver refuses the turn by name.
        self.db_path = Path(db_path) if db_path is not None else None
        self.accepts_attachments = self.db_path is not None
        # The room store the attachment reads open: its profile folder and which of its two placements it is.
        self.root = root if root is not None else (self.db_path.parent if self.db_path is not None else None)
        self.placement = placement or ("profile" if self.db_path is not None and self.db_path.name == "state.db"
                                       else "shared")
        # Stamped on each turn so its frames' member progress lands under the room store that owns the task.
        self.progress_owner = progress_owner or (str(self.db_path) if self.db_path is not None else "in-process")

    def _call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        envelope = self.server._methods[method](f"hosted-room-{next(self._ids)}", params)
        if not isinstance(envelope, dict):
            envelope = {}
        error = envelope.get("error")
        if isinstance(error, dict):
            raise HostedRoomSessionError(
                method, int(error.get("code") or 5000),
                str(error.get("message") or "gateway rejected the request"))
        result = envelope.get("result")
        if not isinstance(result, dict):
            raise HostedRoomSessionError(method, 5000, "gateway returned no result")
        return result

    def resolve_exact(self, *, profile: str, title: str, source: str) -> Mapping[str, Any] | None:
        del source
        result = self._call(
            "session.list", {"profile": profile, "title": title, "include_hidden": True})
        rows = result.get("sessions")
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
            return None
        row = rows[0]
        return {"session_id": row.get("resolved_id") or row.get("id"),
                "title": row.get("title") or title}

    def create(self, *, profile: str, title: str, source: str) -> Mapping[str, Any]:
        return self._call("session.create", {
            "profile": profile, "title": title, "source": source, "hidden": True,
            "room_plumbing": True, "follow_profile_config": True, "close_on_disconnect": False})

    def resume(self, *, profile: str, session_id: str, source: str) -> Mapping[str, Any]:
        return self._call("session.resume", {
            "profile": profile, "session_id": session_id, "omit_messages": True, "source": source})

    def submit(
        self, *, profile: str, session_id: str, prompt: str, source: str, task: HostedTaskIdentity,
        execution_generation: int, on_terminal: Callable[[Mapping[str, Any]], None], member_id: str,
        attachments: Sequence[Mapping[str, Any]] | None = None,
    ) -> Mapping[str, Any]:
        if attachments and self.db_path is None:  # the driver refuses files before submit here
            raise ValueError("attachments_unsupported_on_route: in-process route cannot carry files")
        if not attachments:
            return self._submit(profile, session_id, prompt, source, task, execution_generation,
                                on_terminal, member_id, images=())
        from gateway.session_hosted_attachments import bound_submission_payload, prepare_before_submit
        from gateway.session_ingress_media import capture_lease
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        home = self.server._profile_home(profile)
        # The member's own caches receive its files (the gateway route's owner scope), and the
        # capture lease holds them until prompt.submit has persisted the row that names them.
        with capture_lease():
            token = set_hermes_home_override(str(home)) if home is not None else None
            try:
                inputs = prepare_before_submit(lambda: bound_submission_payload(
                    self, room_id=task.room_id, member_id=member_id, prompt=prompt,
                    attachments=list(attachments)))
            finally:
                if token is not None:
                    reset_hermes_home_override(token)
            return self._submit(profile, session_id, inputs["text"], source, task, execution_generation,
                                on_terminal, member_id,
                                images=[item["path"] for item in inputs.get("attachments", ())])

    def _submit(self, profile, session_id, prompt, source, task, execution_generation, on_terminal,
                member_id, *, images) -> Mapping[str, Any]:
        try:
            return self._call("prompt.submit", {
                "profile": profile, "session_id": session_id, "text": prompt, "source": source,
                **({"_hosted_images": images} if images else {}),
                "_hosted_task": {
                    "room_id": task.room_id, "task_id": task.task_id, "thread_id": task.thread_id,
                    "turn_id": task.turn_id, "execution_generation": execution_generation,
                    "member_id": member_id, "owner": self.progress_owner},
                "_hosted_terminal_callback": on_terminal})
        except HostedRoomSessionError as exc:
            # In-process prompt.submit error envelopes come back before the background turn is
            # admitted; keep that proof so the driver can defer/requeue without an ambiguity lease.
            exc.not_admitted = True
            raise

    def history(self, *, profile: str, session_id: str, source: str) -> Sequence[Mapping[str, Any]]:
        del source
        result = self._call("session.history", {"profile": profile, "session_id": session_id})
        rows = result.get("messages")
        return tuple(row for row in rows if isinstance(row, dict)) if isinstance(rows, list) else ()

    def _session_record(self, session_id: str) -> dict[str, Any] | None:
        with self.server._sessions_lock:
            record = self.server._sessions.get(session_id)
            if record is not None:
                return record
            return next((c for c in self.server._sessions.values()
                         if str(c.get("session_key") or "") == session_id), None)

    def info(self, *, profile: str, session_id: str, source: str) -> Mapping[str, Any]:
        del profile, source
        record = self._session_record(session_id)
        if record is None:
            return {"active": False, "task_id": None}
        lock = record.get("history_lock")
        if not isinstance(lock, _LockType):
            return {"active": bool(record.get("running")), "task_id": None}
        with lock:
            task = record.get("_hosted_room_task")
            result = {"active": bool(record.get("running")),
                      "task_id": task.get("task_id") if isinstance(task, dict) else None}
            progress_at = record.get("progress_at")
            if progress_at is None:
                progress_at = record.get("last_activity_at")
            if isinstance(progress_at, (int, float)) and not isinstance(progress_at, bool):
                result["progress_at"] = float(progress_at)
            pending_reader = getattr(self.server, "_pending_approval_request_payload", None)
            if callable(pending_reader) and (pending := pending_reader(str(record.get("session_key") or ""))):
                result["status"] = "waiting_for_approval"
                result["pending_approval"] = pending
            return result

    def approve(self, *, session_id: str, request_id: str, choice: str) -> Mapping[str, Any]:
        """Resolve one exact local room approval without broad policy changes."""
        return self._call("approval.respond", {
            "session_id": session_id, "request_id": request_id, "choice": choice, "all": False})

    def interrupt(
        self, *, profile: str, session_id: str, source: str, expected_task_id: str
    ) -> Mapping[str, Any] | None:
        del source
        return self._call("session.interrupt", {
            "profile": profile, "session_id": session_id,
            "expected_hosted_task_id": expected_task_id})
