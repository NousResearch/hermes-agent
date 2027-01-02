"""What a swarm script calls: :func:`agent`, :func:`parallel` and :func:`map_items`.

A script is ordinary Python started with ``hermes swarm run FILE``. It runs with the user's own rights, like any
script; nothing here confines it. On resume the whole script runs again and finished agent steps answer from the
record, so the code between steps must do the same thing each time.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import os
import re
import threading
import traceback
from concurrent.futures import as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from agent.i18n import t
from agent.swarm.journal import Journal, digest
from agent.swarm.runtime import (
    AgentRun, HermesPaused, agent_slot, max_agents, run_agent, stop_requested, working_folder,
)

PILOT = 3


class SwarmHalt(BaseException):
    """Ends the run from inside a step. Not an ``Exception``, so a script's own ``except`` cannot swallow it."""


class SwarmStopped(SwarmHalt):
    """The user stopped the run."""


class SwarmPaused(SwarmHalt):
    """The run needs the user before it may go on."""


@dataclass
class _Scope:
    """Where the script is: the position prefix of this branch and how many steps it has taken."""

    prefix: str = ""
    taken: int = 0

    def next(self) -> str:
        self.taken += 1
        return f"{self.prefix}{self.taken}"


@dataclass
class Execution:
    """One attempt at a run, bound while its script executes."""

    journal: Journal
    results: Path
    skip_pilot: bool = False
    replayed: int = 0
    branch_errors: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


_execution: Optional[Execution] = None
_scope: contextvars.ContextVar[_Scope] = contextvars.ContextVar("hermes_swarm_scope")


@contextlib.contextmanager
def executing(execution: Execution):
    global _execution
    _execution = execution
    token = _scope.set(_Scope())
    try:
        yield
    finally:
        _scope.reset(token)
        _execution = None


def _current() -> tuple[Execution, _Scope]:
    scope = _scope.get(None)
    if _execution is None or scope is None:
        raise RuntimeError("Start this script with `hermes swarm run FILE`, and call it only from the script's own "
                           "thread or through parallel()/map_items().")
    return _execution, scope


def agent(
    prompt: str, *, label: Optional[str] = None, schema: Optional[dict[str, Any]] = None,
    cwd: str | os.PathLike[str] | None = None, toolsets: Optional[list[str]] = None,
) -> AgentRun:
    """Run one agent and wait for it. A failed agent is returned (``run.ok`` is False), not raised.

    ``run.text`` is its answer, ``run.data`` the parsed JSON when *schema* (a JSON Schema) is given. *cwd* is the
    folder it works in, *toolsets* narrows its tools, *label* names it in ``status`` and in the results folder.
    """
    execution, scope = _current()
    options = {"schema": schema, "cwd": working_folder(cwd), "toolsets": toolsets}
    pos = scope.next()
    return _step(execution, pos, prompt, label or _short(prompt), options, file=pos)


def _item_step(prompt: str, label: str, options: dict[str, Any], *, file: str) -> AgentRun:
    """The one step of a ``map_items`` branch."""
    execution, scope = _current()
    return _step(execution, scope.next(), prompt, label, options, file=file)


def _step(execution: Execution, pos: str, prompt: str, label: str, options: dict[str, Any], *, file: str) -> AgentRun:
    journal, key = execution.journal, digest([prompt, options])
    if stop_requested():
        raise SwarmStopped
    if (record := journal.finished(pos, key)) is not None:
        run = AgentRun(**{name: record[name] for name in AgentRun.__dataclass_fields__})
        with execution.lock:
            execution.replayed += 1
    else:
        with agent_slot():
            if stop_requested():
                raise SwarmStopped
            journal.start(pos, key, label)
            try:
                run = run_agent(prompt, label=label, **options)
            except HermesPaused as exc:
                raise SwarmPaused(str(exc)) from None
            if stop_requested() and not run.ok:
                raise SwarmStopped  # cut off, not failed: it stays unfinished in the record
            journal.end(pos, asdict(run))
    _write_result(execution.results, file, label, run)
    return run


def _write_result(folder: Path, file: str, label: str, run: AgentRun) -> None:
    """One file per step: the JSON answer, or the text with what went wrong above it."""
    slug = re.sub(r"[^\w-]+", "-", label)[:40].strip("-").lower()
    name = f"{file}-{slug}" if slug else file
    if run.data is not None:
        (folder / f"{name}.json").write_text(json.dumps(run.data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return
    head = "" if run.ok else f"[{run.status}] {run.error}\n\n"
    (folder / f"{name}.md").write_text(f"{head}{run.text}\n", encoding="utf-8")


def parallel(calls: Iterable[Callable[[], Any]], *, limit: Optional[int] = None) -> list[Any]:
    """Call every function at once, at most *limit* at a time, and return their results in order.

    Each function may run several agents one after another, so a slow item never holds the others back. One that
    raises gives an ``AgentRun`` with status ``error`` in its place. *limit* cannot raise
    ``delegation.max_concurrent_children``. That counts the script's own agents, not the subagents they start.
    """
    execution, scope = _current()
    calls = list(calls)
    pos = scope.next()
    tags = [f"b{i}" for i in range(len(calls))]
    execution.journal.group(pos, tags, "parallel")
    return _fan_out(execution, [(f"{pos}.{tag}.", call) for tag, call in zip(tags, calls)], limit)


def map_items(
    template: str, items: Iterable[Any], *, label: Optional[str] = None, pilot: int = PILOT,
    limit: Optional[int] = None, schema: Optional[dict[str, Any]] = None,
    cwd: str | os.PathLike[str] | None = None, toolsets: Optional[list[str]] = None,
) -> list[AgentRun]:
    """Run one agent per item on *template*, with ``{item}`` filled in, and return the runs in order.

    When an item is a dict, ``{name}`` is filled from it too. The first *pilot* items run alone; if any of them
    fails, the run pauses for the user instead of spending the rest of the list (``0`` turns this off).
    """
    execution, scope = _current()
    options = {"schema": schema, "cwd": working_folder(cwd), "toolsets": toolsets}
    pos = scope.next()
    tags: list[str] = []
    branches: list[tuple[str, Callable[[], AgentRun]]] = []
    seen: dict[str, int] = {}
    for i, item in enumerate(items):
        prompt = _fill(template, item)
        content = digest([prompt, options])[:12]
        seen[content] = seen.get(content, -1) + 1  # the same item twice is two steps
        tags.append(f"k{content}-{seen[content]}")
        shown = " ".join(map(_text, item.values())) if isinstance(item, dict) else _text(item)
        name = f"{label or 'item'} {i + 1}: {_short(shown, 30)}"
        step = functools.partial(_item_step, prompt, name, options, file=f"{pos}.{i + 1}")
        branches.append((f"{pos}.{tags[-1]}.", step))
    execution.journal.group(pos, tags, label or "map")
    first = 0 if execution.skip_pilot or pilot >= len(branches) else max(0, pilot)
    runs = _fan_out(execution, branches[:first], limit)
    if bad := [run for run in runs if not run.ok]:
        raise SwarmPaused(t("swarm.pilot_failed", failed=len(bad), pilot=first, rest=len(branches) - first,
                            error=f"{bad[0].status}: {bad[0].error[:300]}"))
    return runs + _fan_out(execution, branches[first:], limit)


def _fan_out(execution: Execution, branches: list[tuple[str, Callable[[], Any]]], limit: Optional[int]) -> list[Any]:
    """Run the branches, each counting its own steps. A halt in one lets the running ones end and starts no more."""
    from agent.daemon_pool import DaemonThreadPoolExecutor
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    if not branches:
        return []
    halted = threading.Event()

    def run(prefix: str, call: Callable[[], Any]) -> Any:
        if halted.is_set():
            return None
        if stop_requested():
            halted.set()
            raise SwarmStopped
        scope = _Scope(prefix)
        _scope.set(scope)
        try:
            result = call()
        except SwarmHalt:
            halted.set()
            raise
        except Exception as exc:  # health: allow BLE001 -- the script's own code; one item must not end the others
            traceback.print_exc()
            with execution.lock:
                execution.branch_errors.append(f"{prefix.rstrip('.')}: {type(exc).__name__}: {exc}")
            execution.journal.branch_failed(prefix)
            return AgentRun("", None, "error", None, "", f"{type(exc).__name__}: {exc}")
        execution.journal.branch_ended(prefix, scope.taken)
        return result

    workers = min(limit or len(branches), max_agents(), len(branches))
    with DaemonThreadPoolExecutor(max_workers=workers, thread_name_prefix="swarm") as pool:
        futures = [pool.submit(contextvars.copy_context().run, run, prefix, call) for prefix, call in branches]
        halts = [exc for future in as_completed(futures) if (exc := future.exception()) is not None]
    if halts:
        raise next((exc for exc in halts if isinstance(exc, SwarmStopped)), halts[0])
    return [future.result() for future in futures]


def _text(item: Any) -> str:
    return item if isinstance(item, str) else json.dumps(item, ensure_ascii=False, default=str)


def _fill(template: str, item: Any) -> str:
    values = {"item": item, **(item if isinstance(item, dict) else {})}
    if "{item}" not in template and not any(f"{{{name}}}" in template for name in values):
        raise ValueError("the template has no {item} to fill in")
    names = "|".join(re.escape(str(name)) for name in values)
    return re.sub(r"\{(" + names + r")\}", lambda m: _text(values[m[1]]), template)


def _short(text: str, width: int = 60) -> str:
    line = " ".join(text.split())
    return line if len(line) <= width else line[: width - 1] + "…"
