"""Opt-in, process-local metadata observer for the classic terminal viewer."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import hashlib
import logging
import math
import os
import queue
import re
import stat
import threading
from types import ModuleType
import uuid

from agent.memory_provider import spawn_context_thread
from hermes_constants import get_hermes_home
from hermes_cli.gateway_connection import ViewerEventFrame, usage_warm_until
from hermes_cli.plugin_identity import plugin_listed
from utils import env_var_enabled

logger = logging.getLogger(__name__)
_PENDING_LIMIT = 64
_ADMISSION_LIMIT = 256
_SOURCE_LIMIT = 256 * 1024
_SNAPSHOT_COUNTERS = {
    "input": "input_tokens", "output": "output_tokens", "prompt": "prompt_tokens",
    "completion": "completion_tokens", "total": "total_tokens", "reasoning": "reasoning_tokens",
    "calls": "api_calls",
}


def _listener_source(config):
    """Read the fixed, explicitly enabled profile entry and verify the bytes we will execute."""
    plugins = config.get("plugins")
    if not isinstance(plugins, Mapping) or plugins.get("isolation", "in_process") != "in_process":
        return None
    registration = plugins.get("terminal_viewer")
    if not isinstance(registration, Mapping):
        return None
    plugin, digest = registration.get("plugin"), registration.get("sha256")
    if not (isinstance(plugin, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,99}", plugin)
            and isinstance(digest, str) and re.fullmatch(r"[a-fA-F0-9]{64}", digest)):
        return None
    enabled, disabled = plugins.get("enabled"), plugins.get("disabled", [])
    names = frozenset({plugin})
    if not (plugin_listed(names, enabled) and isinstance(disabled, list)
            and not plugin_listed(names, disabled)):
        return None
    root = get_hermes_home().resolve()
    entry = root / "plugins" / plugin / "terminal_viewer.py"
    if entry.resolve() != entry or not stat.S_ISREG(entry.lstat().st_mode):
        return None
    from hermes_cli.plugins_cmd_catalog import installed_plugin_removal
    if installed_plugin_removal(plugin, entry.parent) is not None:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(entry, flags)
    with os.fdopen(fd, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            return None
        body = source.read(_SOURCE_LIMIT + 1)
    if len(body) <= _SOURCE_LIMIT and hashlib.sha256(body).hexdigest() == digest.lower():
        return body
    logger.debug("Terminal viewer listener failed its source integrity check")
    return None


def load_terminal_viewer_observer(config, is_current):
    """Return an observer for an enabled, pinned listener, or None."""
    if env_var_enabled("HERMES_SAFE_MODE"):
        return None
    try:
        body = _listener_source(config)
        if body is not None:
            return TerminalViewerObserver(body, is_current)
    except (OSError, RuntimeError):
        logger.debug("Terminal viewer listener unavailable", exc_info=True)
    return None


class TerminalViewerObserver:
    """Deliver ordered metadata without executing listener code on the turn or socket thread."""

    def __init__(self, source, is_current):
        self._is_current = is_current
        self._viewer_id = uuid.uuid4().hex
        self._owner_pid = os.getpid()
        self._pending = queue.Queue(maxsize=_PENDING_LIMIT)
        self._admissions = OrderedDict()
        self._admission_lock = threading.Lock()
        self._unavailable = threading.Event()
        spawn_context_thread(self._run, args=(source,), name="terminal-viewer-observer").start()

    def _run(self, source):
        try:
            module = ModuleType("_hermes_terminal_viewer_listener")
            # Execute the exact bytes the operator pinned, without reopening an import path.
            exec(compile(source, "terminal_viewer.py", "exec"), module.__dict__)
            observe = getattr(module, "observe", None)
            if not callable(observe):
                self._unavailable.set()
                return
        except (Exception, SystemExit):  # health: allow BLE001 -- disabled after a listener import fails
            self._unavailable.set()
            logger.debug("Terminal viewer listener could not load", exc_info=True)
            return
        accepted = None
        while True:
            agent, attachment, event = self._pending.get()
            kind = event["kind"]
            current = self._owns(agent, attachment, event["session_id"])
            key = (event["session_id"], event.get("admission_id"), event.get("execution_generation"))
            if kind in {"accepted", "usage"}:
                if not current:
                    continue
                if kind == "accepted":
                    accepted = key
            else:
                # Only a lifecycle delivered by this worker can close, even after a switch.
                if key != accepted:
                    continue
                accepted = None
                if kind == "reply" and not current:
                    event.pop("reply_observed_at")
                    event.update(kind="settled", outcome="unobserved")
            try:
                observe(event)
            except (Exception, SystemExit):  # health: allow BLE001 -- observer failures cannot affect viewer turns
                logger.debug("Terminal viewer listener callback failed", exc_info=True)

    def _owns(self, agent, attachment, session_id):
        return (self._is_current(agent) and agent.viewer_attachment is attachment
                and agent.session_id == session_id)

    def emit(self, agent, attachment, session_id, kind, **metadata):
        if self._unavailable.is_set() or (kind != "settled" and not self._owns(agent, attachment, session_id)):
            return False
        event = {"version": 1, "kind": kind, "viewer_id": self._viewer_id,
                 "owner_pid": self._owner_pid, "session_id": session_id, **metadata}
        if kind == "accepted":
            key = (event["session_id"], event["admission_id"])
            with self._admission_lock:
                if key in self._admissions:
                    return False
                self._admissions[key] = None
                if len(self._admissions) > _ADMISSION_LIMIT:
                    self._admissions.popitem(last=False)
        try:
            self._pending.put_nowait((agent, attachment, event))
        except queue.Full:
            logger.debug("Terminal viewer listener queue full")
            return False
        return True


def viewer_state_usage(state):
    """Use the live session reading when present, else translate the resume snapshot."""
    if state.usage:
        return state.usage
    snapshot = state.info.get("usage")
    if not isinstance(snapshot, dict):
        return None
    return {**snapshot, **{key: snapshot[alias] for alias, key in _SNAPSHOT_COUNTERS.items()
                          if alias in snapshot and key not in snapshot}}


def session_usage_metadata(usage, counter_keys):
    """Allowlisted session readings, with native cache clock and explicit zeros preserved."""
    metadata = {key: usage[key] for key in counter_keys if type(usage.get(key)) is int}
    speaks, warm_until = usage_warm_until(usage)
    if speaks:
        metadata["prompt_cache_warm_until"] = (
            warm_until if warm_until is not None and math.isfinite(warm_until) else None
        )
    return metadata


class OwnViewerTurn:
    """Evidence scoped to one fresh submit on one uninterrupted viewer attachment."""

    def __init__(self, agent, session_id):
        self.session_id = session_id
        self.attachment = agent.viewer_attachment
        self.connection = agent.connection
        self.state = self.connection.state(session_id)
        self.socket_epoch = self.connection.epoch
        self.resume_serial = self.state.resume_serial
        self.gaps = self.state.gaps
        self.admission_id = None
        self.authority_epoch = None
        self.generation = None
        self.accepted_at = None
        self.observed_at = None
        self.accepted = False
        self.invalidated = False
        self._finished = False
        self._lifecycle_lock = threading.Lock()

    def acknowledged(self, receipt, socket_epoch, accepted_at):
        if not isinstance(receipt, dict) or receipt.get("status") not in {"queued", "started"}:
            return
        admission = receipt.get("admission_id")
        authority_epoch = receipt.get("authority_epoch")
        if (not isinstance(admission, str) or not admission or socket_epoch != self.socket_epoch
                or type(authority_epoch) is not int):
            return
        self.admission_id = admission
        self.authority_epoch = authority_epoch
        self.accepted_at = accepted_at
        if type(receipt.get("execution_generation")) is int:
            self.generation = receipt["execution_generation"]

    def _live(self, agent):
        return (not self.invalidated and self.admission_id is not None
                and getattr(agent._turn, "observation", None) is self
                and agent.viewer_attachment is self.attachment
                and self.connection.epoch == self.socket_epoch
                and self.state.resume_serial == self.resume_serial and self.state.gaps == self.gaps)

    def _emit(self, agent, kind, **metadata):
        return agent.viewer_observer.emit(
            agent, self.attachment, self.session_id, kind,
            admission_id=self.admission_id, execution_generation=self.generation, **metadata,
        )

    def accept(self, agent):
        with self._lifecycle_lock:
            if self._finished or self.accepted or self.generation is None or not self._live(agent):
                return
            self.accepted = self._emit(agent, "accepted", accepted_at=self.accepted_at)
        if self.accepted:
            agent.report_viewer_usage(self.session_id, viewer_state_usage(self.state))

    def read_frame(self, agent, frame, params):
        kind = params.get("type")
        if kind == "session.replay_gap":
            self.invalidated = True
        if not isinstance(frame, ViewerEventFrame) or not self._live(agent):
            return
        if frame.connection_epoch != self.socket_epoch or params.get("session_id") != self.session_id:
            return
        generation = params.get("execution_generation")
        if type(generation) is not int or params.get("authority_epoch") != self.authority_epoch:
            return
        if params.get("admission_id") != self.admission_id:
            if kind == "message.start" and self.generation is not None and generation > self.generation:
                self.invalidated = True
            return
        if self.generation is not None and generation != self.generation:
            self.invalidated = True
            return
        if kind == "message.start" and self.generation is None:
            self.generation = generation
            self.accept(agent)
        if kind == "message.complete" and self.accepted and self.observed_at is None:
            payload = params.get("payload")
            if (isinstance(payload, dict) and payload.get("outcome") == "completed"
                    and payload.get("status", "complete") == "complete"
                    and payload.get("admission_id", self.admission_id) == self.admission_id):
                self.observed_at = frame.observed_at

    def finish(self, agent, result):
        with self._lifecycle_lock:
            if self._finished:
                return
            self._finished = True
            if not self.accepted:
                return
            if result is not None and self._has_live_reply(agent, result) and self._emit(
                agent, "reply", outcome="completed", reply_observed_at=self.observed_at,
            ):
                return
            self._emit(agent, "settled", outcome=_nonreply_outcome(result))

    def _has_live_reply(self, agent, result):
        if self.observed_at is None or not self._live(agent):
            return False
        generation = self.state.info.get("execution_generation")
        if type(generation) is int and generation > self.generation:
            return False
        reply = result.get("final_response")
        return (result.get("completed") is True
                and not (result.get("failed") or result.get("interrupted") or result.get("partial")
                         or result.get("error"))
                and isinstance(reply, str) and bool(reply.strip()))


def _nonreply_outcome(result):
    if not result:
        return "unobserved"
    if result.get("interrupted"):
        return "interrupted"
    return "failed" if result.get("failed") else "unobserved"
