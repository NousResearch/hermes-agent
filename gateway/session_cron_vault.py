"""A bounded vault handoff to viewers of the same scheduled turn."""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from agent.vault_backends.unlock import private_unlocks
from cron.executions import set_execution_vault_wait
from gateway.session_server_requests import ask_viewer
from gateway.session_vault_prompt import UNLOCK_TIMEOUT_S

logger = logging.getLogger(__name__)
_BACKENDS = frozenset({"bitwarden", "onepassword"})


@dataclass
class _Run:
    authority: object
    session_id: str
    job_id: str
    execution_id: str
    task_id: str
    agent: object
    cancel_event: object
    asked: set[str] = field(default_factory=set)
    prompt_lock: threading.Lock = field(default_factory=threading.Lock)

    def cancelled(self) -> bool:
        return (bool(self.cancel_event and self.cancel_event.is_set())
                or bool(getattr(self.agent, "_interrupt_requested", False)))

    def ask(self, backend: str, display_name: str, origin: str) -> str:
        with self.prompt_lock:
            live = self.authority.sessions.get(self.session_id)
            if self.cancelled() or live is None or backend in self.asked:
                return ""
            deadline = time.monotonic() + UNLOCK_TIMEOUT_S

            info = {
                "session_id": self.session_id,
                "backend": backend,
                "origin": origin,
                "expires_at": time.time() + UNLOCK_TIMEOUT_S,
            }
            if not set_execution_vault_wait(self.execution_id, self.job_id, json.dumps(info)):
                return ""
            self.asked.add(backend)
            try:
                value = ask_viewer(
                    live.event_stream, self.session_id, "vault.unlock_prompt",
                    {"backend": backend, "display_name": display_name, "origin": origin},
                    timeout=max(0, deadline - time.monotonic()), cancelled=self.cancelled, wait_for_attach=True,
                )
                return "" if self.cancelled() or time.monotonic() >= deadline else value
            finally:
                try:
                    set_execution_vault_wait(self.execution_id, self.job_id, None)
                except (OSError, sqlite3.Error):
                    # A stale projection stops being visible when the attempt ends or the deadline passes.
                    logger.warning("Could not clear scheduled vault wait for %s", self.execution_id)


_run: ContextVar[_Run | None] = ContextVar("cron_vault_handoff", default=None)


@contextmanager
def scheduled_vault_scope(execution, job, task_id, agent, cancel_event):
    """Bind only the owner-admitted job itself. Preserve all other cron prompt restrictions."""
    if execution is None or job.get("desktop_vault_unlock") is not True or job.get("no_agent"):
        yield
        return
    authority, sid, job_id, execution_id = execution
    if not execution_id or job_id != job["id"]:
        yield
        return
    token = _run.set(_Run(authority, sid, job_id, execution_id, task_id, agent, cancel_event))
    try:
        with private_unlocks():
            yield
    finally:
        _run.reset(token)


def run_for_unlock(task_id: str | None, backend: str):
    run = _run.get()
    if run is not None and run.task_id == task_id and backend in _BACKENDS and not run.cancelled():
        return run
    return None


def pending_vault_unlock(execution: dict | None, now: float) -> dict | None:
    """Read the non-secret projection only for a live, unexpired attempt."""
    if not execution or execution.get("status") != "running" or not execution.get("vault_wait"):
        return None
    info = json.loads(execution["vault_wait"])
    if info["expires_at"] > now:
        return info
    return None
