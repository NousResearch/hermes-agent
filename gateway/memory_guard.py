"""Memory-pressure backstop for the gateway unit's whole cgroup.

The gateway process alone is not the risk. Anything launched from an outer shell
into ``hermes-gateway.service``'s session -- a whole-directory test sweep that
never touches the process registry, a rogue scope, a stuck tool -- charges the
SAME unit cgroup. When that total crosses ``memory.high`` the kernel throttles
every process inside (the exact condition that makes a SIGTERM flush miss
systemd's stop deadline, see ``gateway/agent_cache_pressure.py``); when it
reaches ``memory.max`` the kernel OOM-kills, and the gateway dies with the runaways.

PR #176 stopped registry-managed background jobs from being part of that pool
(each gets its own transient scope with ``MemoryMax``). This module is the
BACKSTOP for everything else: it measures the WHOLE cgroup (``memory.current``
against ``memory.high``/``memory.max``, the ``memory.events`` ``high`` counter,
and PSI pressure at unit and host level), attributes growth per PID, and acts in
three escalating steps with hysteresis (no flapping):

1. ``memory.current`` sustained above ``memory.high`` for ``sustain_secs`` ->
   WARNING naming the largest growth offender (attribution, not just a symptom).
2. The breach persists and the offender keeps growing -> SIGKILL the largest
   offender that is neither the gateway nor one of its supervised children.
   #176 moved managed workers to their own scopes, so what is left inside the
   unit's ``cgroup.procs`` beyond the gateway IS the unscoped-runaway population.
3. Sustained host swap thrash (``/proc/pressure/memory`` ``full`` avg60 over the
   page threshold) -> page: ERROR-level log line operators alert on.

The guard runs OUTSIDE the cgroup it rescues: a dedicated transient user unit
(``hermes-memory-guard.service``, ``systemd-run --user``) with ``MemoryLow`` +
``CPUWeight`` + ``MemorySwapMax=0``, sibling to the gateway unit rather than a
thread inside it. A thread sharing the gateway's cgroup would be throttled and
OOM-killed by the very event it must react to, and dies with the gateway it
watches; the sibling unit keeps its own accounting (rationale in the PR).

Config lives under ``gateway.memory_guard`` in config.yaml (raw config; not a
DEFAULT_CONFIG seed, same FILE_LINES constraint as ``terminal.local_memory_max_mb``).
Kill is ON by default; ``kill_enabled: false`` caps the guard at warn-only.

The decision core (``MemoryGuard.evaluate``) is pure: injected clock, injected
readings. The OS side effects (kill) and the file readers live on their edges.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from gateway.agent_cache_pressure import (
    MB,
    CgroupPressure,
    PsiStat,
    read_cgroup_pressure,
    read_psi,
)

logger = logging.getLogger(__name__)

HOST_PSI_PATH = "/proc/pressure/memory"
PROC_ROOT = "/proc"

ACTION_NONE = "none"
ACTION_WARN = "warn"
ACTION_KILL = "kill"
ACTION_PAGE = "page"

#: transient user unit the guard runs under, sibling to hermes-gateway.service
#: (same stem family as hermes-agent-cache-worker.* from the shutdown drain).
GUARD_UNIT_NAME = "hermes-memory-guard.service"
#: the guard's own ceiling; it reads /proc only, so this is generous headroom.
GUARD_OWN_MEMORY_MAX_MB = 512

# The guard only ever acts on Linux; the getattr keeps import Windows-safe
# (the module is inert there, but the repo scans imports on every platform).
_KILL_SIGNAL = getattr(signal, "SIGKILL", signal.SIGTERM)
_OFF_WORDS = {"off", "false", "no", "0"}
#: the gateway's own argv always names hermes (``hermes gateway run`` or
#: ``python -m hermes_cli ...``); a recycled PID that is not Hermes must never
#: populate the protected set.
_GATEWAY_CMDLINE_MARK = "hermes"


@dataclass(frozen=True)
class MemoryGuardConfig:
    """Resolved ``gateway.memory_guard`` settings (defaults safe on the fleet)."""

    enabled: bool = True
    interval_secs: float = 10.0
    # Act on ~300 s of sustained readings (card), not one flaky sample. This is
    # also the minimum gap between repeated WARN lines for the same episode.
    sustain_secs: float = 300.0
    # After a kill, wait this long before re-evaluating so one runaway does not
    # produce act-per-tick (hysteresis cool-down).
    cooloff_secs: float = 600.0
    # Fraction of memory.high whose sustained breach triggers the WARN rung.
    high_ratio: float = 1.0
    # A process must have grown at least this many megabytes inside the sustained
    # window to be an offender -- distinguishes a runaway from steady-state
    # neighbours. Names the config key verbatim; the bytes conversion happens at
    # the one consumer (the growth floor below), like every other *_mb knob.
    grow_margin_mb: float = 256.0
    kill_enabled: bool = True
    page_enabled: bool = True
    # Host PSI ``full`` avg60 (%) whose sustained breach means the host itself
    # is swapping/thrashing (the "no swap headroom + reclaim storm" outage shape).
    psi_full_avg60_page: float = 50.0
    # The guard's own protection: keep it reclaim-protected and CPU-scheduled.
    # 200 weight doubles the sibling default share so the guard gets CPU on a
    # thrashing host; MemoryLow keeps its pages before the gateway's under
    # reclaim, and MemorySwapMax=0 (spawn site) pins it against swap storms.
    scope_memory_low_mb: int = 256
    cpu_weight: int = 200

    @classmethod
    def from_raw(cls, raw: Optional[dict]) -> MemoryGuardConfig:
        block = ((raw or {}).get("gateway") or {}).get("memory_guard")
        block = block if isinstance(block, dict) else {}
        return cls(
            enabled=_truthy(block.get("enabled"), True),
            interval_secs=_positive_float(block.get("interval_secs"), 10.0),
            sustain_secs=_positive_float(block.get("sustain_secs"), 300.0),
            cooloff_secs=_positive_float(block.get("cooloff_secs"), 600.0),
            high_ratio=_bounded_float(block.get("high_ratio"), 1.0, 0.5, 1.0),
            grow_margin_mb=_nonneg_float(block.get("grow_margin_mb"), 256.0),
            kill_enabled=_truthy(block.get("kill_enabled"), True),
            page_enabled=_truthy(block.get("page_enabled"), True),
            psi_full_avg60_page=_bounded_float(
                block.get("psi_full_avg60_page"), 50.0, 1.0, 100.0),
            scope_memory_low_mb=_pos_int(block.get("scope_memory_low_mb"), 256),
            cpu_weight=_pos_int(block.get("cpu_weight"), 200),
        )


def resolve_memory_guard_config(raw: Optional[dict]) -> MemoryGuardConfig:
    """Public resolver for the ``gateway.memory_guard`` block (raw config dict)."""
    return MemoryGuardConfig.from_raw(raw)


def _truthy(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in _OFF_WORDS
    return bool(value)


def _positive_float(value: Any, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out > 0 else default


def _nonneg_float(value: Any, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out >= 0 else default


def _bounded_float(value: Any, default: float, lo: float, hi: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return min(max(out, lo), hi)


def _pos_int(value: Any, default: int) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError):
        return default
    return out if out > 0 else default


@dataclass(frozen=True)
class ProcessSample:
    """One PID's share of the unit cgroup at one instant."""

    pid: int
    rss_bytes: int
    name: str

    @property
    def rss_mb(self) -> float:
        return self.rss_bytes / MB


@dataclass(frozen=True)
class GuardDecision:
    """What one evaluation tick decided. ``action`` is one of the ACTION_*."""

    action: str
    reason: str
    offender: Optional[ProcessSample] = None
    growth_bytes: float = 0.0
    # The host-thrash PAGE rung fired in the same tick as a cgroup action.
    # Page is log-only and must never be swallowed by (or swallow) containment.
    also_page: bool = False


class GrowthTracker:
    """First/last RSS snapshots per PID; ranks the sustained growers.

    The baseline is taken when the sustained breach window OPENS, so "growth"
    means "grew while we were already breaching" -- exactly the runaway the card
    wants named, and not a process that was simply already big. A process that
    APPEARED mid-window was not there before the breach, so it is charged its
    full current RSS.
    """

    def __init__(self) -> None:
        self._baseline: dict[int, ProcessSample] = {}
        self._latest: dict[int, ProcessSample] = {}

    def reset(self) -> None:
        self._baseline = {}
        self._latest = {}

    def observe_baseline(self, samples: Iterable[ProcessSample], now: float = 0.0) -> None:
        self._baseline = {s.pid: s for s in samples}
        self._latest = dict(self._baseline)

    def observe(self, samples: Iterable[ProcessSample], now: float = 0.0) -> None:
        self._latest = {s.pid: s for s in samples}

    def rewind_baseline_to_latest(self) -> None:
        """Re-open the window: growth is now measured from THIS instant (used
        after a kill, when the old baseline describes a population that died)."""
        self._baseline = dict(self._latest)

    def top_growth(self, min_bytes: float = 0.0) -> list[tuple[ProcessSample, float]]:
        """(sample, growth_bytes) for every PID that grew >= min_bytes since the
        baseline, biggest first. Protection is applied by the caller (the guard,
        not the tracker: the tracker knows RSS, not who is supervised)."""
        out: list[tuple[ProcessSample, float]] = []
        for pid, latest in self._latest.items():
            base = self._baseline.get(pid)
            growth = latest.rss_bytes if base is None else latest.rss_bytes - base.rss_bytes
            if growth >= min_bytes and growth > 0:
                out.append((latest, growth))
        out.sort(key=lambda pair: pair[1], reverse=True)
        return out

    def top_unprotected_growth(self, min_bytes: float, protected: set[int]
                               ) -> Optional[tuple[ProcessSample, float]]:
        """Largest grower that is NOT protected; None when nothing unprotected
        moved (the breach belongs to the gateway itself or its children)."""
        for pair in self.top_growth(min_bytes):
            if pair[0].pid not in protected:
                return pair
        return None


def _describe(sample: ProcessSample, growth_bytes: float) -> str:
    return (f"pid {sample.pid} ({sample.name}): {sample.rss_bytes / MB:.0f} MB RSS, "
            f"+{growth_bytes / MB:.0f} MB sustained")


class MemoryGuard:
    """Stateful hysteresis state machine over pure cgroup/PSI readings.

    Tick order per sample (``evaluate``):

    * no sustained cgroup breach: only the host-PSI page rung can fire.
    * sustained breach, ``< sustain_secs``: record baseline, do nothing.
    * sustained breach, ``>= sustain_secs``: WARN naming the top grower; once a
      warn is another ``sustain_secs`` old and an unprotected process keeps
      growing, KILL the largest one (unless ``kill_enabled`` is off, or nothing
      unprotected is growing).
    * after a kill: cool down ``cooloff_secs`` before acting again.

    The page rung latches once per episode: it pages once when host PSI full
    avg60 stays over threshold for ``sustain_secs``, and re-arms only once PSI
    drops back below the threshold (no page-per-tick during a long thrash).
    """

    def __init__(self, config: MemoryGuardConfig, gateway_pid: int) -> None:
        self.config = config
        self.gateway_pid = gateway_pid
        self._tracker = GrowthTracker()
        self._breach_since: Optional[float] = None
        self._warn_since: Optional[float] = None
        self._last_warn_at: Optional[float] = None
        self._suppressed_until: float = 0.0
        self._page_since: Optional[float] = None
        self._page_latched = False

    def evaluate(
        self,
        pressure: CgroupPressure,
        host_psi: Optional[PsiStat],
        samples: Sequence[ProcessSample],
        now: float,
        protected_pids: Optional[Iterable[int]] = None,
    ) -> GuardDecision:
        """One tick: decide warn/kill/page from the readings. Pure except logging.

        ``protected_pids`` is the supervised-children set; the gateway PID is
        always protected on top of it.
        """
        page = self._eval_page(host_psi, now)
        protected: set[int] = set(protected_pids or ()) | {self.gateway_pid}

        if not pressure.over_high(self.config.high_ratio):
            # Breach (if any) ended; the growth window closes with it.
            self._breach_since = None
            self._warn_since = None
            self._last_warn_at = None
            self._tracker.reset()
            return page

        if self._breach_since is None:
            self._breach_since = now
            self._tracker.observe_baseline(samples, now)
        self._tracker.observe(samples, now)

        sustained = now - self._breach_since
        if now < self._suppressed_until:
            return GuardDecision(
                ACTION_NONE, "acted recently; suppressing until cool-off ends",
                also_page=page.action == ACTION_PAGE)
        if sustained < self.config.sustain_secs:
            return GuardDecision(
                ACTION_NONE,
                f"breach {sustained:.0f}s of {self.config.sustain_secs:.0f}s sustain window",
                also_page=page.action == ACTION_PAGE)

        top = self._tracker.top_unprotected_growth(self.config.grow_margin_mb * MB, protected)
        escalate = (
            self.config.kill_enabled
            and top is not None
            and self._warn_since is not None
            and now - self._warn_since >= self.config.sustain_secs
        )
        if escalate and top is not None:
            sample, growth = top
            # The kill DECISION arms the cool-down and re-baselines attribution,
            # not act_on_decision: the act may be skipped (pid raced away,
            # permission), and re-deciding per tick would be act-per-tick --
            # the flapping this whole rung exists to prevent.
            self._warn_since = None
            self._last_warn_at = None
            self._suppressed_until = now + self.config.cooloff_secs
            self._tracker.rewind_baseline_to_latest()
            return GuardDecision(
                ACTION_KILL,
                f"memory.high breached {sustained:.0f}s; {_describe(sample, growth)} kept "
                f"growing after warning", sample, growth,
                also_page=page.action == ACTION_PAGE)

        # WARN rung: the first warn opens the escalation clock; repeats are
        # spaced by sustain_secs so a long uncontainable breach still speaks up
        # periodically without becoming per-tick spam.
        if self._last_warn_at is None or now - self._last_warn_at >= self.config.sustain_secs:
            self._warn_since = self._warn_since or now
            self._last_warn_at = now
            why = ("no unprotected process is growing (gateway or its children dominate)"
                   if top is None else f"top growth offender: {_describe(*top)}")
            sample = top[0] if top is not None else None
            growth = top[1] if top is not None else 0.0
            return GuardDecision(
                ACTION_WARN,
                f"memory.current {pressure.current} sustained over memory.high "
                f"{pressure.high} for {sustained:.0f}s; {why}",
                sample, growth,
                also_page=page.action == ACTION_PAGE)

        return GuardDecision(
            ACTION_NONE,
            f"warned; escalation in {self.config.sustain_secs:.0f}s unless pressure drops",
            top[0] if top else None, top[1] if top else 0.0,
            also_page=page.action == ACTION_PAGE)

    def _eval_page(self, host_psi: Optional[PsiStat], now: float) -> GuardDecision:
        """Host-wide swap-thrash rung: page once per sustained thrash episode."""
        if not self.config.page_enabled or host_psi is None:
            return GuardDecision(ACTION_NONE, "page rung idle")
        if host_psi.full_avg60 < self.config.psi_full_avg60_page:
            if self._page_latched or self._page_since is not None:
                # pressure relieved: disarm and re-arm for the next episode
                self._page_latched = False
                self._page_since = None
            return GuardDecision(ACTION_NONE, "host PSI below page threshold")
        if self._page_since is None:
            self._page_since = now
        if self._page_latched:
            return GuardDecision(ACTION_NONE, "page already raised for this thrash episode")
        if now - self._page_since >= self.config.sustain_secs:
            self._page_latched = True
            return GuardDecision(
                ACTION_PAGE,
                f"host memory PSI full avg60 {host_psi.full_avg60} sustained over "
                f"{self.config.psi_full_avg60_page} for {self.config.sustain_secs:.0f}s")
        return GuardDecision(ACTION_NONE, "host thrash inside sustain window")

    def note_killed(self, now: float) -> None:
        """Called after a KILL was acted on. A kill changes the population, so
        the next attribution window re-baselines to the current readings and the
        cool-down starts; escalation always begins with a fresh WARN (a new
        offender must be warned before it can be killed -- no act-per-tick)."""
        self._warn_since = None
        self._last_warn_at = None
        self._tracker.rewind_baseline_to_latest()
        self._suppressed_until = now + self.config.cooloff_secs


# ---------------------------------------------------------------------------
# /proc readers (pure given a proc root; degrade to nothing when a PID died)
# ---------------------------------------------------------------------------

def _proc_read(pid: int, filename: str, proc_root: str = PROC_ROOT) -> str:
    try:
        return (Path(proc_root) / str(pid) / filename).read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""


def read_rss_bytes(pid: int, proc_root: str = PROC_ROOT) -> Optional[int]:
    """VmRSS from ``/proc/<pid>/status`` in bytes; None when the process is gone.

    VmRSS is what the kernel charges; smaps_rollup is more exact per-page but
    an order of magnitude slower to read for a whole cgroup's PID set.
    """
    for line in _proc_read(pid, "status", proc_root).splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) > 1 and parts[1].isdigit():
                return int(parts[1]) * 1024
            return None
    return None


def read_comm(pid: int, proc_root: str = PROC_ROOT) -> str:
    name = _proc_read(pid, "comm", proc_root).strip()
    return name or "?"


def read_cgroup_procs(cgroup_dir: Path) -> list[int]:
    """PIDs charged to the cgroup directory; empty when it is gone."""
    try:
        text = (cgroup_dir / "cgroup.procs").read_text(encoding="utf-8-sig")
    except OSError:
        return []
    return [int(line) for line in text.split() if line.isdigit()]


def cgroup_dir_for_pid(pid: int, proc_root: str = PROC_ROOT,
                       cgroup_root: str = "/sys/fs/cgroup") -> Optional[Path]:
    """The v2 cgroup directory of *pid* (``/proc/<pid>/cgroup`` ``0::`` line)."""
    for line in _proc_read(pid, "cgroup", proc_root).splitlines():
        if line.startswith("0::"):
            rel = line[3:].strip().lstrip("/")
            return Path(cgroup_root) / rel if rel else Path(cgroup_root)
    return None


def _ppid_map(proc_root: str = PROC_ROOT) -> dict[int, int]:
    """One pass over /proc: ``{pid: ppid}`` for every readable process."""
    out: dict[int, int] = {}
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return out
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        for line in _proc_read(pid, "status", proc_root).splitlines():
            if line.startswith("PPid:"):
                parts = line.split()
                if len(parts) > 1 and parts[1].isdigit():
                    out[pid] = int(parts[1])
                break
    return out


def child_pids(pid: int, proc_root: str = PROC_ROOT) -> list[int]:
    """Direct children of *pid*. Only DIRECT children need protection here: the
    kill candidate set is already limited to the unit cgroup, and #176 moved
    managed workers out of it with their own scopes."""
    return [candidate for candidate, parent in _ppid_map(proc_root).items() if parent == pid]


def sample_cgroup_processes(cgroup_dir: Path, proc_root: str = PROC_ROOT) -> list[ProcessSample]:
    samples: list[ProcessSample] = []
    for pid in read_cgroup_procs(cgroup_dir):
        rss = read_rss_bytes(pid, proc_root)
        if rss is None:
            continue  # exited between the procs read and the status read
        samples.append(ProcessSample(pid, rss, read_comm(pid, proc_root)))
    return samples


def page_threshold_breached(host_psi: Optional[PsiStat], config: MemoryGuardConfig) -> bool:
    return bool(host_psi) and host_psi.full_avg60 >= config.psi_full_avg60_page


# ---------------------------------------------------------------------------
# Gateway identity, resolved fresh every tick
# ---------------------------------------------------------------------------

def _cmdline_says_hermes(pid: int, proc_root: str) -> bool:
    """PID-reuse sanity: the recorded pid's cmdline must name Hermes. A dead
    gateway whose PID was recycled by an unrelated process must not populate the
    protected set (that would leave the real gateway exposed to a kill). Where
    /proc has no cmdline (zombie) the record fails closed (not protected)."""
    raw = _proc_read(pid, "cmdline", proc_root)
    return bool(raw) and _GATEWAY_CMDLINE_MARK in raw.lower()


def resolve_gateway_pid(proc_root: str = PROC_ROOT,
                        hermes_home: Optional[Path] = None) -> Optional[int]:
    """The live gateway PID from ``<HERMES_HOME>/gateway.pid`` (bare integer or
    JSON record), or None.

    The gateway pid CHANGES on every restart; a PID baked into the guard's
    environment at spawn time goes stale exactly when a new gateway is exposed.
    The pid file is the same source ``gateway.status`` uses, read minimally here
    so the standalone guard process needs none of that module's import chain.
    """
    home = hermes_home
    if home is None:
        try:
            from hermes_constants import get_process_hermes_home
            home = get_process_hermes_home()
        except (ImportError, OSError, ValueError):  # health: allow BLE001-class fallback -- standalone guard process must still resolve the default home
            env_home = os.environ.get("HERMES_HOME", "").strip()
            home = Path(env_home) if env_home else Path.home() / ".hermes"  # health: allow HX001 -- last-resort default when hermes_constants itself failed to import
    try:
        raw = (home / "gateway.pid").read_text(encoding="utf-8-sig").strip()
    except OSError:
        return None
    pid: Optional[int] = None
    if raw.isdigit():
        pid = int(raw)
    else:
        record: Any = None
        with contextlib.suppress(ValueError):
            record = json.loads(raw)
        if isinstance(record, dict):
            try:
                pid = int(record.get("pid"))
            except (TypeError, ValueError):
                pid = None
    if pid is None or not (Path(proc_root) / str(pid)).exists():
        return None
    return pid if _cmdline_says_hermes(pid, proc_root) else None


def resolve_guard_target(gateway_pid: Optional[int], fallback_cgroup: Optional[Path],
                         proc_root: str = PROC_ROOT
                         ) -> tuple[Optional[int], Optional[Path]]:
    """(gateway pid, cgroup dir) for this tick, preferring live sources:
    pid file -> env PID; live cgroup of that PID -> env cgroup path."""
    resolved_cgroup = None
    if gateway_pid is not None:
        resolved_cgroup = cgroup_dir_for_pid(gateway_pid, proc_root)
    return gateway_pid, resolved_cgroup or fallback_cgroup


# ---------------------------------------------------------------------------
# Acting (the only OS side effects)
# ---------------------------------------------------------------------------

def act_on_decision(decision: GuardDecision, *, now: float,
                    guard: Optional[MemoryGuard] = None, kill: Any = None) -> None:
    """Act on a decision: WARN logs, KILL stops the runaway, PAGE logs at error.

    The fleet alerts on the ``HERMES-MEMORY-GUARD`` marker plus severity in the
    journal. KILL refuses the guard's own PID; protected pids are excluded by
    the evaluator itself. PAGE is independent of the cgroup rung
    (``also_page``): the combined outage (thrash + breach) must not lose the
    page just because containment also fired.
    """
    kill = kill or os.kill
    if decision.action == ACTION_WARN:
        logger.warning("HERMES-MEMORY-GUARD WARN: %s", decision.reason)
    elif decision.action == ACTION_KILL:
        if decision.offender is None:
            logger.warning("HERMES-MEMORY-GUARD KILL skipped: %s (no offender)", decision.reason)
        elif decision.offender.pid == os.getpid():
            logger.warning("HERMES-MEMORY-GUARD KILL skipped: target is the guard itself")
        else:
            pid = decision.offender.pid
            logger.warning("HERMES-MEMORY-GUARD KILL: %s -- sending SIGKILL to pid %s",
                           decision.reason, pid)
            try:
                kill(pid, _KILL_SIGNAL)
            except ProcessLookupError:
                logger.info("pid %s already exited before the kill", pid)
            except PermissionError:
                logger.error("cannot SIGKILL pid %s: permission denied", pid)
    elif decision.action == ACTION_PAGE:
        logger.error("HERMES-MEMORY-GUARD PAGE: %s", decision.reason)
    if decision.also_page and decision.action != ACTION_PAGE:
        logger.error("HERMES-MEMORY-GUARD PAGE (beside %s): host swap thrash sustained "
                     "while the unit cgroup is also breaching", decision.action)
    if guard is not None and decision.action == ACTION_KILL:
        # Only a kill opens the cool-down: the WARN rung must stay live so the
        # warn -> kill ladder can close on its own schedule.
        guard.note_killed(now)


# ---------------------------------------------------------------------------
# Runner + spawn
# ---------------------------------------------------------------------------

def _load_raw_config() -> dict:
    """Raw config.yaml for the standalone guard process (the gateway passes its
    own dict instead). Any failure reads as defaults: config trouble must never
    stop the loop that protects the gateway."""
    try:
        from hermes_cli.config import read_raw_config
        return read_raw_config() or {}
    except Exception as exc:  # health: allow BLE001 -- defaults are the safe read; the guard must sample anyway
        logger.warning("memory guard: config read failed (%s); running on defaults", exc)
        return {}


def _env_pid(name: str) -> Optional[int]:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw.isdigit() else None


def run_memory_guard(
    cgroup_dir: Optional[Path],
    gateway_pid: Optional[int],
    config: MemoryGuardConfig,
    *,
    once: bool = False,
    clock: Any = time.monotonic,
    sleep: Any = time.sleep,
    proc_root: str = PROC_ROOT,
) -> Optional[GuardDecision]:
    """Sample -> evaluate -> act, on a fixed cadence. ``once`` for tests/CLI.

    The gateway identity is re-resolved EVERY tick (pid file first, env PID as
    fallback): the guard outlives gateway restarts, and a protected set built
    from a dead PID would expose the freshly restarted gateway to the kill rung.
    """
    guard = MemoryGuard(config, gateway_pid or 0)
    env_cgroup = cgroup_dir
    env_gateway_pid = gateway_pid
    last: Optional[GuardDecision] = None
    while True:
        live_pid = resolve_gateway_pid(proc_root)
        live_pid, live_cgroup = resolve_guard_target(
            live_pid or env_gateway_pid, env_cgroup, proc_root)
        guard.gateway_pid = live_pid or 0
        now = clock()
        decision: Optional[GuardDecision] = None
        if live_cgroup is not None:
            pressure = read_cgroup_pressure(live_cgroup)
            host_psi = read_psi(Path(HOST_PSI_PATH))
            samples = sample_cgroup_processes(live_cgroup, proc_root)
            protected = child_pids(guard.gateway_pid, proc_root) if guard.gateway_pid else []
            decision = guard.evaluate(pressure, host_psi, samples, now, protected)
            act_on_decision(decision, now=now, guard=guard)
        else:
            logger.debug("memory guard: no target cgroup yet; sampling nothing this tick")
        last = decision or last
        if once:
            return decision
        sleep(config.interval_secs)


def build_unit_argv(config: MemoryGuardConfig, *, python_executable: str = sys.executable,
                    hermes_home: Optional[str] = None, gateway_pid: Optional[int] = None,
                    cgroup_path: Optional[str] = None,
                    repo_root: Optional[str] = None,
                    unit_name: str = GUARD_UNIT_NAME) -> list[str]:
    """``systemd-run --user`` argv spawning the guard as its OWN transient unit.

    The unit is a sibling of ``hermes-gateway.service`` under the user manager:
    its memory is NOT the gateway's, so the guard keeps working while the gateway
    cgroup is throttled at ``memory.high`` or being OOM-killed. ``MemoryLow`` +
    ``CPUWeight`` protect it under reclaim/CPU pressure; ``MemorySwapMax=0``
    pins it (the Dec 6 incident showed swapped-out protectors cannot act).
    A transient SERVICE (not ``--scope``) because only a service gets
    ``Restart=always``: a crashed guard must come back without waiting for the
    next gateway boot. A transient service runs under the user manager, NOT as a
    child of this process, so everything it needs travels in ``--setenv``.

    ``unit_name`` defaults to the machine-singleton production name. It exists
    for tests: a unit with ``Restart=always`` that a test stops by name would
    stop a live production guard too, so a test spawns (and therefore owns) a
    distinct name. Production never passes it.
    """
    from hermes_cli._startup_fast import project_root_str

    argv = [
        "systemd-run", "--user", "--unit=" + unit_name, "--collect",
        "--property=Restart=always",
        "--property=RestartSec=5",
        f"--property=MemoryLow={config.scope_memory_low_mb}M",
        f"--property=CPUWeight={config.cpu_weight}",
        f"--property=MemoryMax={GUARD_OWN_MEMORY_MAX_MB}M",
        "--property=MemorySwapMax=0",
    ]
    repo = repo_root or project_root_str()
    argv.append(f"--property=WorkingDirectory={repo}")
    if hermes_home:
        argv.append(f"--setenv=HERMES_HOME={hermes_home}")
    if gateway_pid is not None:
        argv.append(f"--setenv=HERMES_GUARD_GATEWAY_PID={gateway_pid}")
    if cgroup_path:
        argv.append(f"--setenv=HERMES_GUARD_CGROUP={cgroup_path}")
    argv += [python_executable, "-m", "gateway.memory_guard"]
    return argv


def _user_unit_is_active(unit: str) -> bool:
    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", unit],
            capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def start_memory_guard(config: Optional[dict] = None, *,
                       systemd_run: Optional[str] = "systemd-run",
                       spawn: Any = None) -> Optional[str]:
    """Spawn the guard as a transient user unit. Returns the unit name when a
    guard is (or now is) running, else None.

    Gates, in order (each makes the guard a no-op, not an error -- the gateway
    boots happily on a laptop, in Docker, and on Windows where none of this
    applies):

    * ``gateway.memory_guard.enabled`` (default true);
    * a ``systemd-run`` binary and a reachable user manager (else OSError/None);
    * the gateway's OWN cgroup carries a finite memory.high/max -- with no cap
      there is no throttle to police and no unit-OOM to prevent, so a plain dev
      box or container spawn stays clean.

    A gateway restart re-runs this while the old guard unit is still active;
    systemd-run then refuses (unit exists). That is SUCCESS here: one canonical
    unit name means exactly one guard per machine, and the running guard
    re-resolves the new gateway PID from the pid file on its own next tick.
    """
    cfg = MemoryGuardConfig.from_raw(config)
    if not cfg.enabled:
        logger.info("memory guard disabled by config; not spawning")
        return None
    if shutil.which(systemd_run) is None:
        logger.info("systemd-run not found; memory guard cannot spawn its own user unit here")
        return None
    own_cgroup = cgroup_dir_for_pid(os.getpid())
    if own_cgroup is None:
        logger.info("gateway cgroup not resolvable; memory guard not spawning")
        return None
    pressure = read_cgroup_pressure(own_cgroup)
    if pressure.high is None and pressure.maximum is None:
        logger.info("gateway cgroup %s has no memory.high/max cap; memory guard not spawning",
                    own_cgroup)
        return None
    from hermes_constants import get_process_hermes_home
    argv = build_unit_argv(
        cfg,
        hermes_home=str(get_process_hermes_home()),
        gateway_pid=os.getpid(),
        cgroup_path=str(own_cgroup),
    )
    run = spawn or (lambda a: subprocess.run(
        a, capture_output=True, text=True, timeout=20, check=False))
    try:
        result = run(argv)
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("could not spawn the memory guard unit: %s", exc)
        return None
    if isinstance(result, subprocess.CompletedProcess) and result.returncode != 0:
        if _user_unit_is_active(GUARD_UNIT_NAME):
            logger.info("memory guard unit already running (%s); this boot joins it",
                        GUARD_UNIT_NAME)
            return GUARD_UNIT_NAME
        logger.warning("memory guard spawn failed (rc=%s): %s",
                       result.returncode, (result.stderr or "").strip()[:300])
        return None
    logger.info("memory guard spawned as %s watching cgroup %s", GUARD_UNIT_NAME, own_cgroup)
    return GUARD_UNIT_NAME


def start_memory_guard_for_runner(runner: Any) -> Optional[str]:
    """Boot-wiring entry point: spawn the guard for this gateway. Failures are
    logged, never raised -- a missing backstop must not take the gateway down
    at startup.

    The config comes from the raw config.yaml (``_load_raw_config``), NOT from
    ``runner.config``: the runner holds a ``GatewayConfig`` dataclass that has
    already dropped the ``gateway.memory_guard`` block it does not model. Lazy
    raw reads are the established precedent for gateway-side knobs
    (``tools/process_registry_cgroup.py`` resolves ``terminal.local_memory_max_mb``
    the same way per spawn). ``runner`` stays in the signature as the wiring
    seam (and for future identity use: the guard re-resolves the PID itself).
    """
    try:
        return start_memory_guard(_load_raw_config())
    except Exception as exc:  # health: allow BLE001 -- optional boot leg; never block gateway startup
        logger.warning("memory guard start failed: %s", exc)
        return None


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="gateway.memory_guard",
                                     description="Whole-cgroup memory pressure guard")
    parser.add_argument("--interval", type=float, default=None,
                        help="override gateway.memory_guard.interval_secs")
    parser.add_argument("--once", action="store_true",
                        help="single sample + decision, print JSON, then exit")
    args = parser.parse_args(argv)

    config = MemoryGuardConfig.from_raw(_load_raw_config())
    if args.interval is not None:
        config = MemoryGuardConfig(**{**config.__dict__, "interval_secs": args.interval})
    cgroup_env = os.environ.get("HERMES_GUARD_CGROUP", "").strip()  # health: allow HX002 -- boot identity handoff into the transient unit; not a user-facing setting
    cgroup_dir = Path(cgroup_env) if cgroup_env else None
    gateway_pid = resolve_gateway_pid() or _env_pid("HERMES_GUARD_GATEWAY_PID")  # health: allow HX002 -- boot identity handoff into the transient unit; not a user-facing setting
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s memory-guard: %(message)s")
    decision = run_memory_guard(cgroup_dir, gateway_pid, config, once=args.once)
    if args.once:
        print(json.dumps({
            "action": decision.action if decision else "no-target",
            "reason": decision.reason if decision else "",
            "offender": decision.offender.pid if decision and decision.offender else None,
        }))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
