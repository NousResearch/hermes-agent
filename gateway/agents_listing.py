"""Messaging ``/agents``: which running work a chat may list, and the reply that lists it.

A chat sees its own session, the same boundary as ``/resume``. Work the chat started can carry another
key than its route: a conversation it took back from an app keeps the detached key, a process a subagent
handed off carries its parent's ``session_id``, and a ``/bg`` run's processes carry the run's id.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

from agent.i18n import t
from gateway.platforms.event import MessageEvent
from gateway.session import _session_key_namespace
from gateway.session_authorities import active_authority
from gateway.session_detached import detached_key
from gateway.slash_access import authorizing_profile, primary_profile
from hermes_constants import get_process_hermes_home

_LIST_CAP = 12  # /agents shows at most this many rows per section

# A ``/bg`` run's id (its task's name) -> the session key of the chat that started it.
_BG_CHATS: dict[str, str] = {}

# An async job -> the session key of the chat that started it; an entry goes away with its task.
_JOB_CHATS: WeakKeyDictionary[asyncio.Task, str] = WeakKeyDictionary()


def record_job(task: asyncio.Task, session_key: str) -> None:
    """Remember which chat started the async job *task*, so that chat's ``/agents`` counts it."""
    _JOB_CHATS[task] = session_key


def record_bg_run(runner, task: asyncio.Task, run_id: str, session_key: str) -> None:
    """Remember which chat started the ``/bg`` run *task*: nothing else links the two. A run is forgotten
    once it is over and no process carries its id (a ``persist_on_release`` one outlives the run)."""
    task.set_name(run_id)
    live = {job.get_name() for job in runner._background_tasks if isinstance(job, asyncio.Task)}
    live |= set(_process_keys())
    for ended in _BG_CHATS.keys() - live:
        del _BG_CHATS[ended]
    _BG_CHATS[run_id] = session_key
    record_job(task, session_key)


def _process_keys() -> list[str]:
    """The distinct session keys running processes are stored under."""
    from terminal_backends.process_registry import process_registry
    with process_registry._lock:
        return list(dict.fromkeys(p.session_key for p in process_registry._running.values()))


@dataclass(frozen=True)
class _Scope:
    """What one ``/agents`` reply may list."""

    own: frozenset[str]  # the chat's route, plus its current conversation's detached key
    aliases: dict[str, set[str]]  # an agent's session id or a /bg run id -> the session keys it belongs to
    store: Any
    prefix: str | None  # ``--all``: keys starting with it are listed too; None = only the chat's own
    ownerless: bool  # ``--all``: count the async jobs no chat is recorded for
    own_home: str  # the profile (``process_owner`` record) the chat's own turns run in
    all_home: str  # ``--all``: the profile whose sessions *prefix* names

    def owners(self, key: str) -> set[str]:
        """The session keys *key* belongs to; itself when it is one, or names nothing known. Several chats
        can be on one conversation (``/resume`` in a second chat), whether or not an agent runs in one."""
        if key.startswith("agent:"):
            return {key}
        stored = self.store.session_keys_for(key) if self.store is not None else ()
        return self.aliases.get(key, set()).union(stored) or {key}

    def homes(self, key: str) -> list[str]:
        """The profiles whose *key* is listed; none = not listed. An API client names its session, so a bare id
        can be a conversation in several. "" = any: a route names its profile itself."""
        owners = self.owners(key)
        own = any(owner in self.own for owner in owners)
        others = self.prefix is not None and any(owner.startswith(self.prefix) for owner in owners)
        if key.startswith("agent:"):
            return [""] if own or others else []
        return [home for listed, home in ((own, self.own_home), (others, self.all_home)) if listed]

    def lists(self, key: str) -> bool:
        return bool(self.homes(key))


def _own_keys(runner, route: str) -> frozenset[str]:
    """*route* and the detached key of the conversation it names: a turn, process or delegation an app
    started there while the chat was elsewhere keeps that key after the chat's ``/resume``."""
    with suppress(Exception):
        authority = active_authority(runner)
        entry = runner.session_store.lookup_by_session_key(route) if authority is not None else None
        if entry is not None:
            return frozenset({route, detached_key(route, authority.logical_owner(entry.session_id))})
    return frozenset({route})


def _scope(runner, source, *, show_all: bool) -> _Scope:
    from gateway.run import _multiplex_profile_homes
    from terminal_backends.process_owner import profile_record
    aliases = {run_id: {key} for run_id, key in _BG_CHATS.items()}
    for key, agent in (getattr(runner, "_running_agents", None) or {}).items():
        if isinstance(sid := getattr(agent, "session_id", None), str) and sid:
            aliases.setdefault(sid, set()).add(key)
    prefix, ownerless = ("" if show_all else None), show_all
    own_home = all_home = profile_record(runner._resolve_profile_home_for_source(source))
    if show_all and getattr(getattr(runner, "config", None), "multiplex_profiles", False):
        # The admin check read this profile's config, so ``--all`` reaches this profile's sessions only,
        # also when ``profile_routes`` runs the caller's own chat in another profile.
        profile = authorizing_profile(runner, source)
        prefix, ownerless = _session_key_namespace(profile) + ":", profile == primary_profile(runner)
        all_home = profile_record(dict(_multiplex_profile_homes(runner.config)).get(profile) or get_process_hermes_home())
    return _Scope(own=_own_keys(runner, runner._session_key_for_source(source)), aliases=aliases,
                  store=getattr(runner, "session_store", None), prefix=prefix, ownerless=ownerless,
                  own_home=own_home, all_home=all_home)


def _running_processes(scope: _Scope) -> list[dict]:
    from terminal_backends.process_registry import process_registry
    with suppress(Exception):
        # By key: list_sessions() may wait on each process it returns to observe its exit.
        rows = process_registry.list_sessions() if scope.prefix == "" else [
            row for key in _process_keys() for home in scope.homes(key)
            for row in process_registry.list_sessions(session_key=key, home=home)]
        # By id: a process that recorded no profile is listed for each.
        return list({row["session_id"]: row for row in rows if row.get("status") == "running"}.values())
    return []


def _delegations(scope: _Scope) -> list[dict]:
    """Background (async) delegations: delegate_task(background=true)."""
    from agent.subagents.background import list_async_delegations
    with suppress(Exception):
        return [d for d in list_async_delegations()
                if d.get("status") in ("running", "stalling", "finalizing") and scope.lists(d.get("session_key") or "")]
    return []


def _async_jobs(runner, scope: _Scope) -> int:
    """The gateway's unfinished async jobs *scope* covers. A chat's are its ``/bg`` runs, ``/btw`` questions,
    ``/login`` and idle compaction; the others are the gateway's own or over in moments, and count as ownerless."""
    jobs = [task for task in (getattr(runner, "_background_tasks", None) or ())
            if hasattr(task, "done") and not task.done()]
    chats = {task: key for key, task in (getattr(runner, "_cache_expiry_jobs", None) or {}).items()}
    owners = [chats.get(task) or _JOB_CHATS.get(task) if isinstance(task, asyncio.Task) else None for task in jobs]
    return sum(scope.ownerless if owner is None else scope.lists(owner) for owner in owners)


def _clip(text: str, limit: int) -> str:
    return text[: limit - 3] + "..." if len(text) > limit else text


def delegation_lines(d: dict) -> list[str]:
    """/agents rows for one background delegation. Live per-child activity comes from the
    registry's progress sampler: api calls, current tool, seconds since last activity."""
    goal = _clip(" ".join(str(d.get("goal") or "").split()), 70)
    status = d.get("status", "?")
    row = f"- `{d.get('delegation_id', '?')}` · {status}"
    quiet = d.get("stalled_after_quiet_seconds")
    if status == "stalling" and quiet is not None:
        row += t("gateway.agents.no_progress", seconds=f"{quiet:.0f}")
    elif status != "stalling" and d.get("seconds_since_progress", 0) >= 60:
        row += t("gateway.agents.quiet_for", seconds=f"{d['seconds_since_progress']:.0f}")
    if goal:
        row += f" · {goal}"
    lines = [row]
    for i, child in enumerate(d.get("children_activity") or []):
        if not isinstance(child, dict):
            continue
        tool = child.get("current_tool")
        doing = f"`{tool}`" if tool else t("gateway.agents.between_turns")
        index = child["task_index"] + 1 if isinstance(child.get("task_index"), int) else i + 1
        part = t("gateway.agents.child_row", index=index, calls=child.get("api_calls", "?"), doing=doing)
        idle = child.get("seconds_since_activity")
        lines.append(part + (t("gateway.agents.active_ago", seconds=f"{idle:.0f}") if idle is not None else ""))
    return lines


def _capped_rows(items: list, render) -> list[str]:
    """Render up to ``_LIST_CAP`` items via *render* (list of lines each) plus an overflow line."""
    lines: list[str] = []
    for item in items[:_LIST_CAP]:
        lines.extend(render(item))
    if len(items) > _LIST_CAP:
        lines.append(t("gateway.agents.more", count=len(items) - _LIST_CAP))
    return lines


def agents_reply(runner, event: MessageEvent) -> str:
    """The ``/agents [--all]`` reply. ``--all`` needs a configured admin and lists every chat; under
    ``multiplex_profiles``, every chat of the profile whose bot received the command."""
    from gateway.run import _AGENT_PENDING_SENTINEL
    from terminal_backends.process_registry import format_uptime_short
    now = time.time()
    wants_all = "--all" in event.get_command_args().split()
    show_all = wants_all and runner._resume_caller_is_admin(event.source)
    scope = _scope(runner, event.source, show_all=show_all)
    agent_rows: list[dict] = []
    for session_key, agent in (getattr(runner, "_running_agents", {}) or {}).items():
        if not scope.lists(session_key):
            continue
        pending = agent is _AGENT_PENDING_SENTINEL
        _started_state = runner._peek_session_state(session_key)
        agent_rows.append({
            "session_key": session_key,
            "elapsed": max(0, int(now - float((_started_state.turn.started_ts if _started_state else 0.0) or now))),
            "state": t("gateway.agents.state_starting") if pending else t("gateway.agents.state_running"),
            "session_id": "" if pending else str(getattr(agent, "session_id", "") or ""),
            "model": "" if pending else str(getattr(agent, "model", "") or ""),
        })
    agent_rows.sort(key=lambda row: row["elapsed"], reverse=True)
    running_processes, jobs, delegations = _running_processes(scope), _async_jobs(runner, scope), _delegations(scope)

    def _agent_row(idx_row):
        idx, row = idx_row
        current = t("gateway.agents.this_chat") if row["session_key"] in scope.own else ""
        sid = f" · `{row['session_id']}`" if row["session_id"] else ""
        model = f" · `{row['model']}`" if row["model"] else ""
        # A Matrix key names the room: fingerprinted as in /status, wherever the reply goes.
        key = row["session_key"]
        key = runner._redact_matrix_session_key(key) if key.split(":")[2:3] == ["matrix"] else key
        return [f"{idx}. `{key}` · {row['state']} · "
                f"{format_uptime_short(row['elapsed'])}{sid}{model}{current}"]

    def _proc_row(proc):
        cmd = _clip(" ".join(str(proc.get("command", "")).split()), 90)
        ports = "".join(f" · :{port}" for port in proc.get("ports") or ())
        return [f"- `{proc.get('session_id', '?')}` · "
                f"{format_uptime_short(int(proc.get('uptime_seconds', 0)))}{ports} · `{cmd}`"]

    lines = [t("gateway.agents.header"), "", t("gateway.agents.active_agents", count=len(agent_rows))]
    lines += _capped_rows(list(enumerate(agent_rows, 1)), _agent_row)
    lines += ["", t("gateway.agents.running_processes", count=len(running_processes))]
    lines += _capped_rows(running_processes, _proc_row)
    if show_all or jobs:
        lines += ["", t("gateway.agents.async_jobs", count=jobs)]
    if delegations:
        lines += ["", t("gateway.agents.background_delegations", count=len(delegations))]
        lines += _capped_rows(delegations, delegation_lines)
    if not (agent_rows or running_processes or jobs or delegations):
        lines += ["", t("gateway.agents.none")]
    if wants_all and not show_all:
        lines += ["", t("gateway.resume.all_requires_admin")]
    return "\n".join(lines)
