"""Host memory-thrash guard for local commands (``terminal.memory_thrash_guard``).

A host with a large swap never OOM-kills an overcommitted workload: it thrashes, sometimes for an
hour, and every further command Hermes launches feeds it. One monitor thread per process samples
the kernel's memory pressure-stall share (``full avg10``: percent of the last 10 s in which every
non-idle task was stalled on memory), taking the larger of the host's value and this process's
own cgroup's when that cgroup has a memory limit. While the share is at half the trip level a new
command launch waits; once it has stayed at the trip level for the sustain window, the still-running
command this process launched that holds the most memory is stopped through its normal stop path
and its own result says why.

Inert (no thread, no reads) when disabled, off Linux, or on a kernel without pressure-stall
files. Only local commands are measured: a remote backend's memory is not this host's.
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from collections.abc import Callable
from contextvars import Context, copy_context
from dataclasses import dataclass
from typing import Any

from gateway.lifecycle_ledger import sample_pressure_stall
from hermes_cli.config import cfg_get, load_config_readonly
from hermes_platform.host.memory_pressure import (
    cgroup_dir, cgroup_memory_bytes, cgroup_memory_limit_bytes, session_memory_bytes, stall_full_avg10)
from tools.context import is_interrupted

logger = logging.getLogger(__name__)

_SAMPLE_INTERVAL_S = 2.0
_HOLD_MAX_S = 30.0
STOP_SOURCE = "memory_thrash_guard"
_STOP_NOTE = (
    "Stopped by the Hermes host memory guard: this machine was thrashing (memory stall {stall:.0f} "
    "percent for {seconds:.0f} seconds) and this command was the largest Hermes-launched memory "
    "user ({gigabytes:.1f} GB). Rerun it with less parallelism (fewer test workers or build jobs), "
    "or after other heavy commands finish.")
_HOLD_NOTE = "[Hermes waited {seconds:.0f} s before starting this command: host memory was stalled.]"


@dataclass(frozen=True)
class GuardSettings:
    """``terminal.memory_thrash_guard``. The defaults are systemd-oomd's published ones
    (``DefaultMemoryPressureLimit=60%``, ``DefaultMemoryPressureDurationSec=30s``)."""

    enabled: bool = True
    stall_percent: float = 60.0
    sustain_seconds: float = 30.0

    @classmethod
    def from_config(cls, raw: Any) -> GuardSettings:
        defaults = cls()
        if not isinstance(raw, dict):
            return defaults
        numbers = {}
        for key in ("stall_percent", "sustain_seconds"):
            try:
                numbers[key] = float(raw.get(key, getattr(defaults, key)))
            except (TypeError, ValueError):
                logger.warning("terminal.memory_thrash_guard.%s=%r is not a number; using %s",
                               key, raw.get(key), getattr(defaults, key))
        return cls(enabled=bool(raw.get("enabled", True)), **numbers)

    @property
    def hold_percent(self) -> float:
        return self.stall_percent / 2


def memory_stall_percent() -> float | None:
    """Current memory stall share, or ``None`` on a kernel without pressure-stall files."""
    host = sample_pressure_stall().get("memory", {}).get("full_avg10")
    if host is None:
        return None
    own = cgroup_dir()
    if own is None or cgroup_memory_limit_bytes(own) is None:
        return host
    # A capped service or container can thrash against its own limit while the host is idle.
    return max(host, stall_full_avg10(own / "memory.pressure") or 0.0)


@dataclass(eq=False)
class _Foreground:
    """A foreground command: the ``Popen`` its tool call is waiting on."""

    proc: Any
    kill: Callable[[Any], Any]

    def finished(self) -> bool:
        return self.proc.poll() is not None

    def pid(self) -> int | None:
        return self.proc.pid

    def unit(self) -> str:
        return getattr(self.proc, "_hermes_scope_unit", None) or ""

    def stop(self, note: str) -> bool:
        self.proc._hermes_memory_guard_note = note  # read by with_stop_note once the wait returns
        self.kill(self.proc)
        return True


@dataclass(eq=False)
class _Background:
    """A background command: its registry session, the record the agent reads later."""

    session: weakref.ref  # weak: a session whose spawn failed is simply forgotten
    kill: Callable[..., dict]

    def finished(self) -> bool:
        return (session := self.session()) is None or session.exited

    def pid(self) -> int | None:
        return session.pid if (session := self.session()) is not None else None

    def unit(self) -> str:
        return session.systemd_unit if (session := self.session()) is not None else ""

    def stop(self, note: str) -> bool:
        if (session := self.session()) is None:
            return False
        # Before the kill: the completion notice snapshots the output as the kill finishes.
        session.append_output_if_running(f"\n{note}\n")
        result = self.kill(session.id, source=STOP_SOURCE, consume_output=False)
        return result.get("status") in ("killed", "already_exited")


@dataclass(eq=False)
class _Launched:
    """One local command this process started and may have to stop."""

    context: Context  # the launching turn's: a stop writes that profile's process receipt
    command: _Foreground | _Background
    # The foreground command this one was before it yielded to the background.
    yielded: _Foreground | None = None

    def finished(self) -> bool:
        return self.command.finished()

    def pid(self) -> int | None:
        return self.command.pid()

    def unit(self) -> str:
        return self.command.unit()

    def stop(self, note: str) -> bool:
        return self.context.run(self.command.stop, note)


def memory_by_command(commands: list[_Launched]) -> dict[_Launched, int]:
    """Bytes each still-running command holds, resident plus swapped out. A command in its own
    transient scope is read from that cgroup; any other from the processes of the session it
    leads (every local launch starts a new session), in one pass over ``/proc``."""
    usage: dict[_Launched, int] = {}
    by_session: dict[int, _Launched] = {}
    for command in commands:
        if (pid := command.pid()) is None:
            continue
        unit = command.unit()
        # The pid's cgroup is trusted only while it is the scope itself: before systemd-run
        # moved it, or without a scope, it is this process's cgroup with everything else in it.
        cgroup = cgroup_dir(pid) if unit else None
        scoped = cgroup_memory_bytes(cgroup) if cgroup is not None and cgroup.name == unit else None
        if scoped is None:
            by_session[pid] = command
        else:
            usage[command] = scoped
    for pid, used in session_memory_bytes(by_session).items():
        usage[by_session[pid]] = used
    return usage


class MemoryThrashGuard:
    """The process-wide monitor, its launch hold and the commands it may stop."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._active: bool | None = None  # None until the first launch decides
        self._settings = GuardSettings()
        self._level = 0.0
        self._launched: list[_Launched] = []
        self._stalled_since: float | None = None
        self._next_stop_at = 0.0

    def active(self) -> bool:
        if self._active is None:
            with self._changed:
                if self._active is None:
                    self._active = self._start()
        return self._active

    def _start(self) -> bool:
        self._settings = GuardSettings.from_config(cfg_get(load_config_readonly(), "terminal", "memory_thrash_guard"))
        level = memory_stall_percent() if self._settings.enabled else None
        if level is None:
            return False
        self._level = level
        # Not a context thread: one monitor serves every profile of this process, and each stop
        # runs in the context its own command was launched in (``_Launched.context``).
        monitor = threading.Thread(  # health: allow HX012 -- process-wide monitor; stops run in each command's context
            target=self._run, name="memory-thrash-guard", daemon=True)
        monitor.start()
        return True

    def _run(self) -> None:
        while True:
            time.sleep(_SAMPLE_INTERVAL_S)
            try:
                self._tick()
            except Exception:  # a failed stop (kill paths raise) must not end the monitor
                logger.warning("host memory guard: sample failed", exc_info=True)

    def _tick(self) -> None:
        level = memory_stall_percent() or 0.0
        now = time.monotonic()
        with self._changed:
            self._level = level
            self._launched = [command for command in self._launched if not command.finished()]
            running = list(self._launched)
            self._changed.notify_all()
        if level < self._settings.stall_percent:
            self._stalled_since = None
            return
        if self._stalled_since is None:
            self._stalled_since = now
        stalled_for = now - self._stalled_since
        if stalled_for < self._settings.sustain_seconds or now < self._next_stop_at:
            return
        usage = memory_by_command(running)
        victim = max(usage, key=usage.__getitem__, default=None)
        if victim is None or not usage[victim]:
            return
        # Set first: a stop that raises still gets the full window before the next victim.
        self._next_stop_at = now + self._settings.sustain_seconds
        note = _STOP_NOTE.format(stall=level, seconds=stalled_for, gigabytes=usage[victim] / 2**30)
        stopped = victim.stop(note)
        logger.warning("host memory guard: memory stall %.0f%% for %.0fs; %s pid %s (%.1f GB, largest of %d)",
                       level, stalled_for, "stopped" if stopped else "could not stop", victim.pid(),
                       usage[victim] / 2**30, len(usage))

    def hold_launch(self) -> float:
        """Wait while memory is stalled at half the trip level, at most ``_HOLD_MAX_S`` and never
        past a user interrupt; returns the seconds waited. Without pressure this is two attribute
        reads: the monitor's last sample decides, so a launch does no I/O for it."""
        if not self.active() or self._level < self._settings.hold_percent:
            return 0.0
        started = time.monotonic()
        with self._changed:
            while (self._level >= self._settings.hold_percent and not is_interrupted()
                   and (left := started + _HOLD_MAX_S - time.monotonic()) > 0):
                self._changed.wait(min(left, 0.2))  # short slices: the interrupt bit has no notifier
        return time.monotonic() - started

    def track(self, command: _Foreground | _Background) -> None:
        if self.active():
            launched = _Launched(copy_context(), command)
            with self._changed:
                self._launched.append(launched)

    def hand_over(self, proc: Any, background: _Background | None) -> None:
        with self._changed:
            for launched in self._launched:
                foreground = launched.yielded or launched.command
                if isinstance(foreground, _Foreground) and foreground.proc is proc:
                    launched.yielded = foreground
                    launched.command = background or foreground


_guard = MemoryThrashGuard()


def hold_launch() -> str:
    """Hold a model-facing launch while memory is stalled; returns the sentence its result should
    carry, or ``""`` when it did not wait."""
    waited = _guard.hold_launch()
    return _HOLD_NOTE.format(seconds=max(waited, 1.0)) if waited else ""


def track_foreground(proc: Any, kill_proc: Callable[[Any], Any]) -> None:
    """Make a just-spawned foreground command a candidate for the guard's stop."""
    _guard.track(_Foreground(proc, kill_proc))


def hold_background_launch(session: Any, kill_session: Callable[..., dict]) -> Any:
    """Hold a background launch like a foreground one, note the wait at the head of the output
    the agent reads later, and make *session* a candidate for the guard's stop. Returns *session*."""
    if note := hold_launch():
        session.append_output(f"{note}\n")
    _guard.track(_Background(weakref.ref(session), kill_session))
    return session


def handed_to_background(proc: Any, session: Any, kill_session: Callable[..., dict]) -> None:
    """A foreground command yielded to the background as *session*: a stop now has to reach the
    record the agent reads later."""
    _guard.hand_over(proc, _Background(weakref.ref(session), kill_session))


def handoff_failed(proc: Any) -> None:
    """The yield did not take and the foreground wait resumed: stop *proc* as a foreground command."""
    _guard.hand_over(proc, None)


def with_stop_note(proc: Any, result: dict) -> dict:
    """Append the guard's reason to the result of a foreground command it stopped."""
    note = getattr(proc, "_hermes_memory_guard_note", None)
    # Exit 0: the command finished on its own in the instant before the stop reached it.
    if note and result.get("returncode") != 0:
        output = result.get("output", "")
        result["output"] = f"{output}\n{note}" if output else note
        result["memory_guard_stopped"] = True
    return result