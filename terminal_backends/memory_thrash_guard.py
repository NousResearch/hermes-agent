"""Host memory-thrash guard for local commands (``terminal.memory_thrash_guard``, off by default).

A host with a large swap never OOM-kills an overcommitted workload: it thrashes, sometimes for an
hour, and every further command Hermes launches feeds it. One monitor thread per process samples
the kernel's memory pressure-stall file (its "full" line: time in which every non-idle task was
stalled on memory) for the host and, when this process's own cgroup is under a memory limit, for
that cgroup too; the larger reading counts.

- Trip: the MEAN stall share over the last ``sustain_seconds``, taken from the kernel's cumulative
  stall counter, reaches ``stall_percent``. A mean, because a real thrash oscillates: during one
  recorded storm whose ten-minute means were 20 and 25 percent the kernel's own 10 s average read
  28, 3 and 1 at three instants, so a level that must hold without a dip never trips.
- In the stall: the host's "full" line also fills up when one foreign cgroup thrashes against its
  own limit on an otherwise quiet machine, so a trip alone says nothing about this process's
  commands. A command is in the stall when the cgroup that holds it (its own transient scope,
  otherwise this process's cgroup) spent at least half of ``stall_percent`` of the same window
  with a task stalled (the "some" line, again from the cumulative counter, from the command's
  first reading when it started inside the window). While the host is in full stall every running
  task is stalled, so a command running through a host-wide thrash shows about as much; one
  whose cgroup shows none is idle or the stall lives elsewhere, and stopping it relieves nothing.
  A cgroup without a pressure file (the root cgroup, cgroup v1, per-cgroup pressure switched
  off) cannot say: the host's file stands in for it.
- Stop: at a trip, the command in the stall that holds the most memory is stopped through its
  normal stop path, and its own result says why.
- Hold: a trip with a command of this process in the stall establishes a storm; until a full
  window is back under half of ``stall_percent`` (or trips with none of them in it) a new launch
  waits. A trip with no own command in the stall stops nothing and holds nothing.

Inert (no thread, no reads) when disabled, off Linux, or on a kernel without pressure-stall
files. Only local commands are measured: a remote backend's memory is not this host's.
"""

from __future__ import annotations

import logging
import math
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Iterable
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.runtime_scope import bind_state, scope_for_profile
from gateway import lifecycle_ledger
from hermes_cli.config import cfg_get, load_config_readonly
from hermes_constants import get_routing_process_hermes_home
from hermes_platform.host import facts
from hermes_platform.host.memory_pressure import (
    MemoryStall, cgroup_dir, cgroup_memory_bytes, cgroup_memory_cap_bytes, memory_stall, session_memory_bytes,
    sibling_cgroup_memory_bytes)
from tools.context import is_interrupted

logger = logging.getLogger(__name__)

_SAMPLE_INTERVAL_S = 2.0
_HOLD_MAX_S = 30.0
# A command holding less than this share of the machine's memory is never stopped: that
# cannot relieve a stall, so it would only cost the user the command.
_VICTIM_FLOOR_SHARE = 0.05
STOP_SOURCE = "memory_thrash_guard"
_STOP_NOTE = (
    "Stopped by the Hermes host memory guard: this machine was thrashing (memory stall {stall:.0f} "
    "percent for {seconds:.0f} seconds) and this command was the largest Hermes-launched memory "
    "user ({gigabytes:.1f} GB). Rerun it with less parallelism (fewer test workers or build jobs), "
    "or after other heavy commands finish.")
_HOLD_NOTE = "[Hermes waited {seconds:.0f} s before starting this command: host memory was stalled.]"


@dataclass(frozen=True)
class GuardSettings:
    """``terminal.memory_thrash_guard``. Off unless enabled: it stops a running command. The trip
    level is measured: over nine heavy days a many-core host under heavy but healthy swap use kept
    its ten-minute mean stall in single digits, while a recorded hour-long thrash that ended in a
    freeze averaged 20 to 25 percent."""

    enabled: bool = False
    stall_percent: float = 20.0
    sustain_seconds: float = 120.0

    @classmethod
    def from_config(cls, raw: Any) -> GuardSettings:
        defaults = cls()
        if not isinstance(raw, dict):
            return defaults
        numbers = {}
        # A zero or negative level trips every window, a zero window acts on a single sample.
        for key, ceiling in (("stall_percent", 100.0), ("sustain_seconds", math.inf)):
            try:
                number = float(raw.get(key, getattr(defaults, key)))
            except (TypeError, ValueError):
                number = math.nan
            if math.isfinite(number) and 0 < number <= ceiling:
                numbers[key] = number
            else:
                logger.warning("terminal.memory_thrash_guard.%s=%r is not a positive number%s; using %s", key,
                               raw.get(key), "" if ceiling == math.inf else f" up to {ceiling:g}", getattr(defaults, key))
        return cls(enabled=bool(raw.get("enabled", defaults.enabled)), **numbers)

    @property
    def hold_percent(self) -> float:
        return self.stall_percent / 2


def _launch_profile_settings() -> GuardSettings:
    """Settings of the profile this process was launched as. One guard serves every profile of
    the process, and what it protects is the host, so the turn that happens to launch the first
    command must not decide. Read in a fresh context: it carries no turn's scope, so the bind
    can neither move that turn's profile nor be refused by a hosted one."""
    def read() -> GuardSettings:
        # A config read needs the home alone: no secrets, no terminal policy.
        with bind_state(scope_for_profile(get_routing_process_hermes_home()), secrets={}, terminal=False):
            return GuardSettings.from_config(cfg_get(load_config_readonly(), "terminal", "memory_thrash_guard"))

    return Context().run(read)


@dataclass(frozen=True)
class _Sample:
    at: float                    # time.monotonic()
    # Cumulative "full" stall of each pressure file the trip reads: the host's, the own limited
    # cgroup's. By file, so a counter is only ever compared with itself (a process can change cgroup).
    stalled_us: dict[Path, int]
    # Cumulative "some" stall of the cgroup holding each running command, with the file it was
    # read from: systemd moves a command into its scope a moment after it starts.
    commands: dict[_Launched, tuple[Path, int]] = field(default_factory=dict)


def read_memory_stall(running: Iterable[_Launched] = ()) -> _Sample | None:
    """One reading of the memory stall, for the host and for each of *running*; ``None`` on a
    kernel without pressure-stall files."""
    host_file = lifecycle_ledger._PSI_ROOT / "memory"
    host = memory_stall(host_file)
    if host is None:
        return None
    readings: dict[Path, MemoryStall | None] = {host_file: host}

    def stall_of(cgroup: Path | None) -> tuple[Path, MemoryStall]:
        file = cgroup / "memory.pressure" if cgroup is not None else host_file
        if file not in readings:
            readings[file] = memory_stall(file)
        # No pressure file for this cgroup: the host's stands in.
        return (file, reading) if (reading := readings[file]) is not None else (host_file, host)

    own = cgroup_dir()
    full = {host_file: host.full_us}
    # A capped service or container can thrash against its own limit while the host is idle.
    if own is not None and cgroup_memory_cap_bytes(own) is not None:
        file, limited = stall_of(own)
        full[file] = limited.full_us
    commands = {}
    for command in running:
        file, reading = stall_of(_own_scope(command) or own)
        commands[command] = (file, reading.some_us)
    return _Sample(time.monotonic(), full, commands)


def stalled_commands(window: deque[_Sample], level: float) -> list[_Launched]:
    """The running commands that are in the stall: the cgroup holding each spent *level* percent
    or more of the window with a task stalled on memory. A command is measured from its first
    reading in *window*, and only against the same file's counter."""
    newest = window[-1]
    stalled = []
    for command, (file, total) in newest.commands.items():
        first = next(sample for sample in window if sample.commands.get(command, (None, 0))[0] == file)
        seconds = newest.at - first.at
        # Microseconds stalled per second of wall time, as a percent.
        if seconds > 0 and (total - first.commands[command][1]) / (seconds * 1e4) >= level:
            stalled.append(command)
    return stalled


def _victim_floor_bytes() -> int:
    """Smallest command worth stopping: ``_VICTIM_FLOOR_SHARE`` of physical RAM, or of the memory
    limit this process's cgroup is under when that is smaller (a container's RAM is its limit)."""
    own = cgroup_dir()
    sizes = (facts.ram_total_bytes(), cgroup_memory_cap_bytes(own) if own is not None else None)
    return int(_VICTIM_FLOOR_SHARE * min((size for size in sizes if size), default=0))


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


def _own_scope(command: _Launched) -> Path | None:
    """cgroup of *command*'s own transient scope, once the command is in it. The pid's cgroup is
    trusted only while it is the scope itself: before systemd-run moved it, or without a scope,
    it is this process's cgroup with everything else in it."""
    unit, pid = command.unit(), command.pid()
    cgroup = cgroup_dir(pid) if unit and pid is not None else None
    return cgroup if cgroup is not None and cgroup.name == unit else None


def memory_by_command(commands: list[_Launched]) -> dict[_Launched, int]:
    """Bytes each still-running command holds, resident plus swapped out. A command in its own
    transient scope is read from that cgroup; any other from the processes of the session it
    leads (every local launch starts a new session), in one pass over ``/proc``."""
    usage: dict[_Launched, int] = {}
    by_session: dict[int, _Launched] = {}
    for command in commands:
        if (pid := command.pid()) is None:
            continue
        scope = _own_scope(command)
        scoped = cgroup_memory_bytes(scope) if scope is not None else None
        if scoped is None:
            by_session[pid] = command
        else:
            usage[command] = scoped
    for pid, used in session_memory_bytes(by_session).items():
        usage[by_session[pid]] = used
    return usage


def larger_foreign_scope(victim: _Launched, used: int, running: list[_Launched]) -> tuple[str, int] | None:
    """``(unit, bytes)`` of the largest ``hermes-*.scope`` next to *victim*'s own scope that this
    process did not launch and that holds more than *used* bytes; ``None`` when there is none or
    *victim* has no scope. Every Hermes process puts its commands' scopes under the same parent,
    so this is how one process sees that the host's largest Hermes command is another's."""
    cgroup = _own_scope(victim)
    if cgroup is None:
        return None
    own = {command.unit() for command in running}
    foreign = {name: size for name, size in sibling_cgroup_memory_bytes(cgroup, "hermes-*.scope").items()
               if name not in own and size > used}
    return max(foreign.items(), key=lambda item: item[1], default=None)


class MemoryThrashGuard:
    """The process-wide monitor, its launch hold and the commands it may stop."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._active: bool | None = None  # None until the first launch decides
        self._settings = GuardSettings()
        # Established by a trip with a command of this process in the stall: launches wait.
        self._storm = False
        self._launched: list[_Launched] = []
        self._window: deque[_Sample] = deque()
        # The last trip was left to another Hermes process whose command was larger.
        self._deferred = False

    def active(self) -> bool:
        if self._active is None:
            with self._changed:
                if self._active is None:
                    self._active = self._start()
        return self._active

    def _start(self) -> bool:
        self._settings = _launch_profile_settings()
        first = read_memory_stall() if self._settings.enabled else None
        if first is None:
            return False
        self._window.append(first)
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
        with self._changed:
            self._launched = [command for command in self._launched if not command.finished()]
            running = list(self._launched)
        sample = read_memory_stall(running)
        if sample is None:
            return
        self._window.append(sample)
        # Keep one sample at least sustain_seconds old: the window is measured from it.
        while len(self._window) > 2 and sample.at - self._window[1].at >= self._settings.sustain_seconds:
            self._window.popleft()
        first = self._window[0]
        seconds = sample.at - first.at
        if seconds < self._settings.sustain_seconds:
            return
        if seconds > 2 * max(self._settings.sustain_seconds, _SAMPLE_INTERVAL_S):
            # The monitor did not run for a long time (this process was paused or starved). The
            # counter says how much stalled since, not when: a stall that ended minutes ago
            # must not stop a command now.
            self._restart_window(sample)
            return
        # Microseconds stalled per second of wall time, as a percent.
        share = max((stalled - first.stalled_us[file] for file, stalled in sample.stalled_us.items()
                     if file in first.stalled_us), default=0) / (seconds * 1e4)
        if share < self._settings.stall_percent:
            self._deferred = False
            if share < self._settings.hold_percent:
                self._set_storm(False)
            return
        stalled = stalled_commands(self._window, self._settings.hold_percent)
        # Whatever is decided, the next decision needs a full window of its own (also when the
        # stop below raises): a stopped command's memory takes that long to show in the mean.
        self._restart_window(sample)
        self._set_storm(bool(stalled))
        if stalled:
            self._act(stalled, share, seconds)
        else:
            logger.info("host memory guard: memory stall %.0f%% for %.0fs, but none of this process's %d running"
                        " command(s) is stalled with it: the stall is elsewhere; nothing stopped, launches not"
                        " held", share, seconds, len(running))

    def _set_storm(self, storm: bool) -> None:
        with self._changed:
            self._storm = storm
            self._changed.notify_all()

    def _restart_window(self, sample: _Sample) -> None:
        self._window.clear()
        self._window.append(sample)

    def _act(self, running: list[_Launched], share: float, seconds: float) -> None:
        """Stop the largest of *running*, the commands that are in the stall."""
        usage = memory_by_command(running)
        floor = _victim_floor_bytes()
        victim = max((command for command, used in usage.items() if used >= floor),
                     key=usage.__getitem__, default=None)
        stalled = f"memory stall {share:.0f}% for {seconds:.0f}s"
        if victim is None:
            logger.warning("host memory guard: %s, but none of this process's %d stalled command(s) holds"
                           " %.1f GB or more; nothing stopped", stalled, len(usage), floor / 2**30)
            return
        held = usage[victim] / 2**30
        # Several Hermes processes trip in the same second; only the one that owns the host's
        # largest command should act. Once: that owner may have the guard off.
        other = None if self._deferred else larger_foreign_scope(victim, usage[victim], running)
        self._deferred = other is not None
        if other is not None:
            logger.warning("host memory guard: %s; %s of another Hermes process holds %.1f GB, more than this"
                           " process's largest command (%.1f GB): left to its owner for one window",
                           stalled, other[0], other[1] / 2**30, held)
            return
        stopped = victim.stop(_STOP_NOTE.format(stall=share, seconds=seconds, gigabytes=held))
        logger.warning("host memory guard: %s; %s pid %s (%.1f GB, largest of %d)", stalled,
                       "stopped" if stopped else "could not stop", victim.pid(), held, len(usage))

    def hold_launch(self) -> float:
        """Wait while a storm is established, at most ``_HOLD_MAX_S`` and never past a user
        interrupt; returns the seconds waited. Without a storm this is two attribute reads: the
        monitor decides, so a launch does no I/O for it."""
        if not self.active() or not self._storm:
            return 0.0
        started = time.monotonic()
        with self._changed:
            while (self._storm and not is_interrupted()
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
    """Hold a model-facing launch while a memory storm with this process's commands in it is
    established; returns the sentence its result should carry, or ``""`` when it did not wait."""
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