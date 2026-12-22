"""Built-in no_agent job runners: Hermes code a cron job runs in process instead of a script file.

A job opts in with the reserved script name ``hermes-builtin:<runner>:<argument>``. The script runner
dispatches it here before any file lookup, inside the job's already-bound profile scope, and treats
the ``(ok, output)`` it returns exactly like a script's (empty output is a silent run, ``ok=False``
is a failed run with incident and alert handling). Runners are named in a table, never looked up
from the job, so a job can only start code listed below.

Like a script, a built-in run is bounded by ``cron.script_timeout_seconds`` and stops on the run's
cancel event: it runs on a worker thread the dispatcher stops waiting for at the deadline or on
cancel, and the runner calls ``check_run()`` between reads and before every commit, so an abandoned
run raises there and never commits a queue row or a cursor after it was given up on.
"""

from __future__ import annotations

import contextvars
import importlib
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

from cron import executions

logger = logging.getLogger(__name__)

__all__ = ["BUILTIN_PREFIX", "BuiltinStopped", "builtin_runner", "builtin_script", "check_run", "hand_over_output",
           "is_builtin_job", "on_stop"]

BUILTIN_PREFIX = "hermes-builtin:"

# runner name -> "module:function" taking (job, argument) and returning (ok, output).
_RUNNERS: dict[str, str] = {
    "awareness-watch": "awareness.watch_jobs:run_watch_job",
    "awareness-tick": "awareness.pipeline:run_tick_job",
    "awareness-digest": "awareness.pipeline:run_digest_job",
    "awareness-checkin": "awareness.pipeline:run_checkin_job",
}

_POLL_SECONDS = 0.25


class BuiltinStopped(Exception):
    """The run was cancelled or ran past its timeout; raised at the runner's next ``check_run()``."""


@dataclass
class _RunControl:
    cancel_event: Any = None
    deadline: Optional[float] = None
    abandoned: threading.Event = field(default_factory=threading.Event)
    on_stop: list[Callable[[], object]] = field(default_factory=list)

    def stop(self) -> None:
        self.abandoned.set()
        for callback in list(self.on_stop):
            try:
                callback()
            except Exception:  # health: allow BLE001 -- one failed stop hook must not skip the others
                logger.warning("built-in run: stop callback failed", exc_info=True)

    def check(self) -> None:
        if self.abandoned.is_set() or (self.cancel_event is not None and self.cancel_event.is_set()):
            raise BuiltinStopped("cancelled")
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise BuiltinStopped("timed out")


_control: contextvars.ContextVar[Optional[_RunControl]] = contextvars.ContextVar("builtin_run_control", default=None)


def check_run() -> None:
    """Raise ``BuiltinStopped`` when the built-in run this code serves was cancelled or timed out;
    a no-op outside a built-in run (a direct call, a test)."""
    control = _control.get()
    if control is not None:
        control.check()


@contextmanager
def on_stop(callback: Callable[[], object]) -> Iterator[None]:
    """Call ``callback`` (from the dispatching thread) if the built-in run is cancelled or times out
    while the block runs: how a long step such as an agent turn is told to stop."""
    control = _control.get()
    if control is None:
        yield
        return
    control.on_stop.append(callback)
    try:
        yield
    finally:
        control.on_stop.remove(callback)


def builtin_script(runner: str, argument: str) -> str:
    return f"{BUILTIN_PREFIX}{runner}:{argument}"


def is_builtin_job(job: dict) -> bool:
    return str(job.get("script") or "").startswith(BUILTIN_PREFIX)


def pinned_home(job: dict, platform: str, target: Optional[dict]) -> Optional[dict]:
    """Keep a queued built-in post on its original chat and thread. Only a still-current home
    retains home mirroring; a former home follows the explicit destination rules."""
    pin = job.get("_pinned_home")
    if not (isinstance(pin, list) and len(pin) == 3 and pin[0] == platform and is_builtin_job(job)):
        return target
    if target and [target.get(k) for k in ("platform", "chat_id", "thread_id")] == pin:
        return target
    return {"platform": platform, "chat_id": pin[1], "thread_id": pin[2], "_resolved_from": "explicit"}


def hand_over_output(job: dict, success: bool) -> bool:
    """Called by the scheduler right before it sends a run's result: for a built-in job's own
    output (a successful run; a failure notice never carries it), book that its delivery starts
    (``cron.executions.hand_over_output``), so a run that ends without getting here provably sent
    none of it. False: the attempt was settled elsewhere meanwhile, so nothing may be sent."""
    if not (success and is_builtin_job(job) and job.get("execution_id")):
        return True
    return executions.hand_over_output(str(job["execution_id"]))


@dataclass
class _Outcome:
    result: Optional[tuple[bool, str]] = None
    error: Optional[BaseException] = None


# How long a stopped run is waited for before the dispatcher returns: the job stays "running" (no
# overlapping fire) while the stopped step winds down.
_STOP_GRACE_SECONDS = 30.0


def _stop_and_wait(control: _RunControl, worker: threading.Thread) -> None:
    control.stop()
    worker.join(_STOP_GRACE_SECONDS)
    if worker.is_alive():
        logger.warning("built-in run %s still winding down after %.0fs", worker.name, _STOP_GRACE_SECONDS)


def _run_bounded(run: Callable[[], tuple[bool, str]], name: str, cancel_event: Any,
                 timeout: Optional[float]) -> tuple[bool, str]:
    control = _RunControl(cancel_event=cancel_event,
                          deadline=time.monotonic() + timeout if timeout else None)
    outcome = _Outcome()

    def body() -> None:
        _control.set(control)
        try:
            outcome.result = run()
        except BuiltinStopped as exc:
            outcome.result = (False, f"Built-in job {name} stopped: {exc}")
        except BaseException as exc:  # health: allow BLE001 -- re-raised on the dispatching thread below
            outcome.error = exc

    worker = threading.Thread(target=contextvars.copy_context().run, args=(body,), name=f"builtin-{name}",
                              daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(_POLL_SECONDS)
        if cancel_event is not None and cancel_event.is_set():
            _stop_and_wait(control, worker)
            from cron.cancellation import cancel_reason
            return False, f"Script cancelled: {cancel_reason(cancel_event)}"
        if control.deadline is not None and time.monotonic() > control.deadline and worker.is_alive():
            _stop_and_wait(control, worker)
            return False, f"Script timed out after {timeout:g}s: built-in job {name}"
    if outcome.error is not None:
        raise outcome.error
    return outcome.result or (False, f"Built-in job {name} returned nothing")


def builtin_runner(script: Any) -> Optional[Callable[..., tuple[bool, str]]]:
    """The in-process runner for a built-in script name, else None (a real script file). The runner
    takes ``(job, cancel_event=None, timeout=None)``."""
    text = str(script or "")
    if not text.startswith(BUILTIN_PREFIX):
        return None
    name, _, argument = text[len(BUILTIN_PREFIX):].partition(":")
    target = _RUNNERS.get(name)
    if target is None:
        return lambda _job, cancel_event=None, timeout=None: (False, f"Unknown built-in job {name!r}.")
    module_name, _, function = target.partition(":")
    run = getattr(importlib.import_module(module_name), function)

    def run_and_settle(job: dict, cancel_event: Any = None, timeout: Optional[float] = None) -> tuple[bool, str]:
        ok, output = _run_bounded(lambda: run(job, argument), name, cancel_event, timeout)
        if ok:
            # A silent success skips the delivery step that resolves incidents for other jobs, so a
            # watcher that recovered would keep its "broken" incident open forever. Same best-effort
            # helper as that step: a store error never turns the good run into a failure.
            from cron.scheduler import _resolve_incidents_for_recovered_job
            _resolve_incidents_for_recovered_job(job)
        return ok, output

    return run_and_settle
