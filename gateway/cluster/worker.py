"""One bounded, ordered tool channel in a receiver-owned worktree. No agent or model."""
from __future__ import annotations

import asyncio
from concurrent.futures import Future
from dataclasses import dataclass
import logging
from queue import Queue
import threading

from agent.delegation_context import delegated_child_context
from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from agent.subagents.cluster.policy import Cluster
from agent.subagents.config import _subagent_auto_deny
from agent.subagents.redaction import redact_child_result, redact_child_text
from agent.subagents.worktree import create_subagent_worktree, finalize_subagent_worktree
from hermes_constants import get_hermes_home
from terminal_backends.lifecycle import cleanup_vm
from tools.calls import handle_function_call
from tools.context import set_interrupt
from tools.terminal_tool import (
    FOREGROUND_MAX_TIMEOUT, _get_approval_callback, clear_session_cwd, record_session_cwd,
    set_approval_callback, trailing_amp_background_command,
)

logger = logging.getLogger(__name__)
LEASE_SECONDS = 45
_FILE_TOOLS = frozenset({"read_file", "write_file", "patch", "search_files"})


def _foreground(args: dict) -> bool:
    command = args.get("command")
    timeout = args.get("timeout", min(180, FOREGROUND_MAX_TIMEOUT))
    return (args.keys() <= {"command", "timeout", "workdir", "background"}
            and args.get("background", False) is False and isinstance(command, str)
            and trailing_amp_background_command(command) is None
            and type(timeout) is int and 0 < timeout <= FOREGROUND_MAX_TIMEOUT)


@dataclass(frozen=True)
class Call:
    seq: int
    name: str
    args: dict
    fingerprint: str

    @classmethod
    def parse(cls, data: dict, fingerprint: str, cluster: Cluster) -> Call | None:
        if data.keys() != {"seq", "name", "args"}:
            return None
        seq, name, args = data["seq"], data["name"], data["args"]
        if type(seq) is not int or seq < 1 or not isinstance(name, str) or name not in cluster.tools:
            return None
        if not isinstance(args, dict) or "device" in args or "cross_profile" in args:
            return None
        if name not in _FILE_TOOLS and not (name == "terminal" and _foreground(args)):
            return None
        return cls(seq, name, args, fingerprint)


class Worker:
    def __init__(self, run_id: str, cluster: Cluster):
        self.run_id = run_id
        self.cluster = cluster
        self.home = get_hermes_home()
        self.cancelled = threading.Event()
        self.cwd: str | None = None
        self._lock = threading.Lock()
        self._thread_id: int | None = None
        self._queue: Queue[tuple[Call, Future] | None] = Queue()
        # Only the gateway loop advances this cursor. Keep one response for a lost reply,
        # never a durable copy of the command, arguments or output.
        self._last: tuple[Call, Future] | None = None
        self._closing = False
        self._tick = 0
        self._expiry = asyncio.get_running_loop().call_later(LEASE_SECONDS, self.interrupt)

    def disarm(self):
        self._expiry.cancel()

    def interrupt(self, message=None):
        with self._lock:
            self.cancelled.set()
            if self._thread_id is not None:
                set_interrupt(True, thread_id=self._thread_id)
        self._queue.put(None)

    def heartbeat(self, data: dict) -> bool:
        tick = data.get("tick")
        if type(tick) is not int or tick <= self._tick or self.cancelled.is_set() or self._closing:
            return False
        self._tick = tick
        self.disarm()
        self._expiry = asyncio.get_running_loop().call_later(LEASE_SECONDS, self.interrupt)
        return True

    def finish(self) -> bool:
        if self._last and not self._last[1].done():
            return False
        self._closing = True
        self._queue.put(None)
        return True

    def submit(self, data: dict, fingerprint: str) -> Future | None:
        if self._closing or not self.cwd or self.cancelled.is_set():
            return None
        call = Call.parse(data, fingerprint, self.cluster)
        if call is None:
            return None
        if self._last:
            last, result = self._last
            if call.fingerprint == last.fingerprint:
                return result
            if call.seq != last.seq + 1 or not result.done():
                return None
        elif call.seq != 1:
            return None
        self._last = call, Future()
        self._queue.put(self._last)
        return self._last[1]

    def _serve(self):
        while (item := self._queue.get()) is not None:
            call, result = item
            with self._lock:
                if self.cancelled.is_set():
                    result.set_result({"status": "cancelled"})
                    return
                self._thread_id = threading.get_ident()
            try:
                output = handle_function_call(
                    call.name, call.args.copy(), self.run_id, session_id=self.run_id,
                    enabled_tools=sorted(self.cluster.tools), enabled_toolsets=list(self.cluster.toolsets),
                )
                result.set_result({"status": "ok", "output": redact_child_text(output)})
            except Exception:
                result.set_result({"status": "failed"})
                raise
            finally:
                with self._lock:
                    self._thread_id = None
                    set_interrupt(False)

    def _execute(self, path: str):
        token = set_session_cwd(path)
        record_session_cwd(self.run_id, path)
        previous = _get_approval_callback()
        set_approval_callback(_subagent_auto_deny)
        try:
            with delegated_child_context(self.run_id):
                self.cwd = path
                self._serve()
        finally:
            self.cwd = None
            set_approval_callback(previous)
            clear_session_cwd(self.run_id)
            reset_session_cwd(token)
            cleanup_vm(self.run_id)

    def run(self, data: dict, store):
        status = {"status": "failed", "error": "Worker failed; check the receiving gateway"}
        try:
            project = self.cluster.projects[data["project"]]
            tree = create_subagent_worktree(
                str(project), self.run_id, revision=data["revision"],
                worktree_dir=self.home / "cluster-worktrees" / project.name)
            if tree is None:
                return
            try:
                self._execute(tree["path"])
                status = {"status": "cancelled" if self.cancelled.is_set() else "completed"}
            finally:
                status["workspace"] = finalize_subagent_worktree(tree)
        except Exception:
            logger.exception("Linked checkout %s failed", self.run_id)
        finally:
            store.update_status(self.run_id, redact_child_result(status))
