"""Run one agent from code and wait for its answer: :func:`run_agent`.

The agent is an ordinary subagent. It is built, run, checked and cleaned up by ``agent.subagents``, so the user's
``delegation`` settings (model route, approvals, worktree isolation, how many run at once) apply unchanged. As for
any subagent, the limit on how many run at once counts per parent: agents that delegate have their own.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from agent.subagents.batch import _Batch

logger = logging.getLogger(__name__)

# A subagent status of "completed" with one of these exit reasons is an answer cut short, not a finished one.
_UNFINISHED_EXITS = frozenset({"max_iterations", "incomplete"})


class HermesPaused(RuntimeError):
    """``hermes pause`` is on, so no new agent may start."""


@dataclass(frozen=True)
class AgentRun:
    """What one agent returned.

    ``status``: ``completed``, or why it is not: ``incomplete`` (ran out of turns), ``schema_invalid`` (``text`` is
    the raw answer), ``blocked``, ``failed``, ``timeout``, ``interrupted``, ``error``. ``data`` is the parsed answer
    when a schema was given and met. ``checks``: the commands the agent ran and how they ended, from its tool
    results. ``error`` says what went wrong.
    """

    text: str
    data: Any
    status: str
    checks: Any
    child_id: str
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "completed"


@dataclass
class _FullTextBatch(_Batch):
    """Keeps the whole answer: the batch trims it to fit a parent's context, and here no context receives it.

    *answers* is a list because the batch may be copied before it runs; the copy shares it.
    """

    answers: list[str] = field(default_factory=list)

    def run_child(self, i: int, task: dict[str, Any], child: Any) -> dict[str, Any]:
        entry = super().run_child(i, task, child)
        self.answers.append(str(entry.get("summary") or ""))
        return entry


_BUILD_LOCK = threading.Lock()  # agent construction is not thread-safe
_hosts: dict[str, Any] = {}  # cwd -> parent agent
_stopped = threading.Event()
_slots: Optional[threading.BoundedSemaphore] = None
_slots_lock = threading.Lock()
_holding = threading.local()


def max_agents() -> int:
    """How many agents this process starts at once: ``delegation.max_concurrent_children``. Subagents that those
    agents start themselves are counted by their own parent, not here."""
    from agent.subagents.config import _get_max_concurrent_children
    return _get_max_concurrent_children()


@contextlib.contextmanager
def agent_slot() -> Iterator[None]:
    """Wait for one of this process's agent slots. A thread that already holds one keeps it."""
    global _slots
    if getattr(_holding, "slot", False):
        yield
        return
    with _slots_lock:
        if _slots is None:
            _slots = threading.BoundedSemaphore(max_agents())
    while not _slots.acquire(timeout=0.5):
        if _stopped.is_set():
            break
    else:
        _holding.slot = True
    try:
        yield
    finally:
        if getattr(_holding, "slot", False):
            _holding.slot = False
            _slots.release()


def stop_agents(reason: str) -> None:
    """Stop every agent of this process, nested ones included. Later calls return ``interrupted`` at once."""
    from agent.interrupt_compat import request_hard_interrupt
    _stopped.set()
    for host in list(_hosts.values()):
        request_hard_interrupt(host, reason, tool_reason=reason)


def stop_requested() -> bool:
    return _stopped.is_set()


def close_hosts() -> None:
    """Release the parent agents (model clients, session store) at the end of the process."""
    while _hosts:
        _, host = _hosts.popitem()
        with contextlib.suppress(Exception):
            host.close()


def working_folder(cwd: str | os.PathLike[str] | None) -> str:
    """The folder an agent given *cwd* really works in, as of now."""
    return os.path.realpath(os.path.expanduser(os.fspath(cwd)) if cwd else os.getcwd())


def _host(cwd: str) -> Any:
    """The parent for *cwd*. Call with ``_BUILD_LOCK`` held."""
    from agent.swarm.host import build_host, prepare_process
    if cwd not in _hosts:
        if not _hosts:
            prepare_process()
        _hosts[cwd] = build_host(cwd)
    return _hosts[cwd]


def run_agent(
    prompt: str, *, label: Optional[str] = None, schema: Optional[dict[str, Any]] = None,
    cwd: str | os.PathLike[str] | None = None, toolsets: Optional[list[str]] = None,
) -> AgentRun:
    """Run one agent on *prompt* and return when it ends. Safe to call from several threads.

    *schema*: a JSON Schema the answer must meet (one correction turn is allowed). *cwd*: the folder it starts in,
    default this process's. *toolsets*: narrows its tools; it never gets one that the tool settings of the surface
    this process was started from leave out. An agent that fails is returned with its status, not raised.
    ``ValueError`` means the call itself is wrong; :class:`HermesPaused` that the user paused Hermes.
    """
    from agent.estop import is_engaged
    from agent.subagents.output_schema import coerce_output_schema
    from hermes_constants import profile_cli_selector
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    schema, error = coerce_output_schema(schema)
    if error:
        raise ValueError(error)
    folder = working_folder(cwd)
    if not os.path.isdir(folder):
        raise ValueError(f"cwd is not a folder: {folder}")
    with agent_slot():
        if _stopped.is_set():
            return _not_started()
        if is_engaged():
            raise HermesPaused(f"Hermes is paused (`hermes {profile_cli_selector()}resume` lifts it)")
        batch = _build(prompt, schema, folder, toolsets)
        if isinstance(batch, AgentRun):
            return batch
        logger.info("swarm agent %s started: %s", batch.children[0][2]._subagent_id, label or prompt[:80])
        from agent.subagents.batch import _run_batch
        with _subagent_approvals():
            entry = json.loads(_run_batch(batch, False))["results"][0]
    return _agent_run(entry, batch.answers[-1] if batch.answers else "", schema)


@contextlib.contextmanager
def _subagent_approvals() -> Iterator[None]:
    """Dangerous commands in this block go to ``delegation.subagent_auto_approve`` (deny by default), in any process.

    A plain Python program has no marker that says who could approve, and the approval gate lets such a process do
    everything. Where a chat or an unattended place (cron, webhook, ``-q``) already decides, that stays.
    """
    from approval import context
    if (context._no_user_can_answer() or context._is_unattended_turn_approval_context()
            or context._is_gateway_approval_context()):
        yield
        return
    token = context.set_hermes_interactive_context(True)
    try:
        yield
    finally:
        context.reset_hermes_interactive_context(token)


def _build(prompt: str, schema: Optional[dict[str, Any]], folder: str,
           toolsets: Optional[list[str]]) -> _FullTextBatch | AgentRun:
    """The built subagent in a batch of one, or the refusal of a call no subagent could be built for."""
    from agent.subagents import config
    from agent.subagents.batch import _capture_origin
    from agent.subagents.live_log import create_live_transcripts
    from agent.subagents.spawn import _build_children, _parent_live_home, _routes_for
    from agent.subagents.toolsets import plugin_list_error
    cfg = config._load_config()
    if refusal := config.limits_unavailable(cfg):
        return AgentRun("", None, "error", None, "", refusal)
    task = {"goal": prompt}
    with _BUILD_LOCK:
        host = None if _stopped.is_set() else _host(folder)
        if host is None or _stopped.is_set():  # a stop that came while the host was built did not reach it
            return _not_started()
        if toolsets and (problem := plugin_list_error(host, list(toolsets))):
            raise ValueError(problem)
        routes, error = _routes_for([task], cfg, None, host, {})
        if error := error or routes[0].error:
            return AgentRun("", None, "error", None, "", error)
        home = _parent_live_home(host)
        creds = routes[0].creds
        live_id, writers, paths = create_live_transcripts(
            [task], None, model=creds.get("model"), provider=creds.get("provider"), home=home)
        origin = _capture_origin()
        children, error = _build_children(
            [task], [schema], routes, top_role="leaf", max_iterations=config._get_max_iterations(),
            parent_agent=host, live_deleg_id=live_id, live_writers=writers,
            rebuild=[{"toolsets": list(toolsets)}] if toolsets else None)
    if error:
        return AgentRun("", None, "error", None, "", error)
    return _FullTextBatch([task], children, host, creds, None, "leaf", 1, live_id, writers, paths, *origin,
                          time.monotonic(), live_home=home)


def _not_started() -> AgentRun:
    return AgentRun("", None, "interrupted", None, "", "Stopped before it started.")


def _agent_run(entry: dict[str, Any], text: str, schema: Optional[dict[str, Any]]) -> AgentRun:
    from agent.subagents.output_schema import extract_json_candidate
    status, data = str(entry.get("status") or "error"), None
    error = str(entry.get("error") or "")
    if status == "completed" and entry.get("exit_reason") in _UNFINISHED_EXITS:
        status, error = "incomplete", error or "The agent stopped before it finished."
    if schema is not None and status == "completed":
        if entry.get("schema_valid"):
            openers = {"object": "{", "array": "["}.get(str(schema.get("type")), "{[")
            data = json.loads(extract_json_candidate(text, openers))
        else:
            status, error = "schema_invalid", "; ".join(entry.get("schema_errors") or ["The answer does not match."])
    return AgentRun(text, data, status, entry.get("checks"), str(entry.get("subagent_id") or ""), error)
