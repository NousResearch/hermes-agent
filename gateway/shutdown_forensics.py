"""Shutdown forensics — capture context when the gateway receives SIGTERM/SIGINT.

``shutdown_signal_handler`` runs synchronously inside the asyncio loop, so
:func:`snapshot_shutdown_context` is a fast (<10ms) non-blocking probe and
:func:`spawn_async_diagnostic` is a fire-and-forget ``ps`` walk in a detached
subprocess. Anything that waits belongs in the async helper, never in the probe.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from gateway.restart import DEFAULT_GATEWAY_CRON_DRAIN_TIMEOUT, launchd_job_label, resolve_systemd_timeout_stop_sec
import contextlib

_SIGNAL_NAME_BY_NUM: dict[int, str] = {
    int(getattr(signal, _name)): _name
    for _name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGQUIT", "SIGUSR1", "SIGUSR2")
    if getattr(signal, _name, None) is not None
}

# Sentinel for a unit whose stop timeout is unbounded (``TimeoutStopSec=infinity``).
# systemd never SIGKILLs such a unit on stop, so the drain always fits.
_SYSTEMD_STOP_TIMEOUT_UNBOUNDED_US = -1

# Where this process's cgroup membership is read from. A module-level seam so
# tests can point it elsewhere instead of patching ``open`` globally.
_CGROUP_PATH = "/proc/self/cgroup"


def _signal_name(sig: Any) -> str:
    """Human-readable signal name (``str(sig)`` as fallback)."""
    if sig is None:
        return "UNKNOWN"
    try:
        sig_int = int(sig)
    except (TypeError, ValueError):
        return str(sig)
    return _SIGNAL_NAME_BY_NUM.get(sig_int, f"signal#{sig_int}")


def _read_proc_field(pid: int, key: str) -> Optional[str]:
    """Read a single field from /proc/<pid>/status.  Linux only; None elsewhere."""
    with contextlib.suppress(OSError), open(f"/proc/{pid}/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(key + ":"):
                return line.split(":", 1)[1].strip()
    return None


def _proc_summary(pid: int) -> dict[str, Any]:
    """Compact /proc/<pid> identity (pid, name, state, ppid, uid). Never reads cmdline/argv —
    those bytes are not safe to persist (tokens, URIs, ``-e KEY=`` overlays)."""
    summary: dict[str, Any] = {"pid": pid}
    if pid <= 0:
        return summary
    for out_key, proc_key in (("name", "Name"), ("state", "State")):
        if (value := _read_proc_field(pid, proc_key)) is not None:
            summary[out_key] = value
    if (ppid := _read_proc_field(pid, "PPid")) is not None:
        with contextlib.suppress(ValueError):
            summary["ppid"] = int(ppid)
    if (uid := _read_proc_field(pid, "Uid")) is not None:
        summary["uid"] = uid.split()[0] if uid else uid  # "real effective saved fs"
    return summary


def _read_marker(path: Path) -> Optional[str]:
    """Return the marker file's text, or None if absent/unreadable."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except OSError:
        return None


def snapshot_shutdown_context(received_signal: Any = None) -> dict[str, Any]:
    """Fast (<10ms) snapshot of who/what is asking us to shut down: signal name/number, own + parent
    /proc summaries, systemd parentage, takeover/planned-stop markers, TracerPid, 1-min load,
    timestamps. Pure stdlib, never raises, never blocks."""
    pid, ppid = os.getpid(), os.getppid()
    ctx: dict[str, Any] = {
        "ts": time.time(), "ts_monotonic": time.monotonic(),
        "signal": _signal_name(received_signal),
        "signal_num": int(received_signal) if received_signal is not None else None,
        "pid": pid, "ppid": ppid, "parent": _proc_summary(ppid), "self": _proc_summary(pid),
    }
    for ctx_key, env_key in (("systemd_invocation_id", "INVOCATION_ID"),
                             ("systemd_journal_stream", "JOURNAL_STREAM")):
        if os.environ.get(env_key):
            ctx[ctx_key] = os.environ[env_key]
    # Supervision is read from what the supervisor stamps (systemd: INVOCATION_ID; our launchd
    # plist: the ai.hermes job label), never from ppid==1: on macOS every orphan (a Desktop- or
    # terminal-started gateway whose parent quit) is reparented to launchd, pid 1, so ppid==1 read
    # "under_systemd=yes" on a gateway nothing would revive (#103236).
    ctx["under_systemd"] = bool(os.environ.get("INVOCATION_ID"))
    ctx["supervisor"] = "systemd" if ctx["under_systemd"] else ("launchd" if launchd_job_label() else "none")
    # High load points at "something crushing the box" rather than an external killer.
    with contextlib.suppress(OSError, AttributeError):
        ctx["loadavg_1m"] = os.getloadavg()[0]
    # Nonzero TracerPid means a debugger/strace is attached.
    with contextlib.suppress(TypeError, ValueError):
        if (tracer := _read_proc_field(pid, "TracerPid")) is not None and tracer != "0":
            ctx["tracer_pid"] = int(tracer) if tracer.isdigit() else tracer
            ctx["tracer"] = _proc_summary(int(tracer)) if tracer.isdigit() else None
    # Race hint: a takeover marker on disk that does NOT name us is a smoking gun for "another
    # --replace instance is killing us". Filenames mirror gateway.status; literals keep the signal-
    # handler path import-light.
    with contextlib.suppress(Exception):
        hermes_home_str = os.path.expanduser(os.environ.get("HERMES_HOME", ""))
        if hermes_home_str:
            raw = _read_marker(Path(hermes_home_str) / ".gateway-takeover.json")
            if raw is not None:
                ctx["takeover_marker"] = raw[:300]
                ctx["takeover_marker_for_self"] = (f'"target_pid": {pid}' in raw
                                                   or f"'target_pid': {pid}" in raw)
            raw = _read_marker(Path(hermes_home_str) / ".gateway-planned-stop.json")
            if raw is not None:
                ctx["planned_stop_marker"] = raw[:300]
    return ctx


def _async_diagnostic_script(signal_name: str, self_pid: int) -> str:
    """POSIX listing used by the detached diagnostic. Columns are identity/resource only — no argv."""
    return (
        f"echo '=== shutdown diagnostic @ {signal_name} ==='; "
        "echo '--- date ---'; date -u +%Y-%m-%dT%H:%M:%SZ; "
        "echo '--- ps (top 60 by cpu, comm only) ---'; "
        # ``sort`` instead of GNU ``--sort=-pcpu`` so BSD ps (macOS) produces a listing too; the header
        # line is echoed first so ``sort`` does not bury it among the 0.0-cpu rows.
        "ps -eo pid,ppid,user,pcpu,pmem,stat,comm 2>/dev/null | { IFS= read -r h; echo \"$h\"; sort -nrk4; } | head -60; "
        f"echo '--- pstree of self ---'; pstree -pl {self_pid} 2>/dev/null | head -40 || true; "
        "echo '--- loadavg ---'; cat /proc/loadavg 2>/dev/null || sysctl -n vm.loadavg 2>/dev/null || true; "
        "echo '--- recent dmesg (oom/killed) ---'; "
        "dmesg -T 2>/dev/null | tail -20 || journalctl --user -n 20 --no-pager 2>/dev/null | tail -20 || true; "
        "echo '=== end ==='"
    )


def spawn_async_diagnostic(log_path: Path, signal_name: str, *,
                           timeout_seconds: float = 5.0) -> Optional[int]:
    """Fire-and-forget ``ps``-style snapshot appended to ``log_path``: a detached subprocess (own
    ``timeout`` so a wedged ``ps`` self-cleans) rather than a blocking process listing in the signal
    handler, which can freeze the loop >2s on a busy host. Returns the subprocess PID, or ``None``
    on failure / Windows (bash -c is available on every POSIX target; Windows has no ps anyway).
    The listing is comm-only: full argv is not persisted.
    """
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    if sys.platform == "win32":
        return None
    script = _async_diagnostic_script(signal_name, os.getpid())
    try:  # O_APPEND so concurrent diagnostics from rapid signals don't trample each other
        fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    except OSError:
        return None
    with contextlib.suppress(OSError):  # tighten logs created 0644 by earlier releases
        os.fchmod(fd, 0o600)
    # GNU ``timeout`` (Homebrew: ``gtimeout``) is absent from stock macOS; without it the detached
    # script still cannot block teardown, so run it unbounded rather than skip the diagnostic.
    timeout_bin = shutil.which("timeout") or shutil.which("gtimeout")
    bound = [timeout_bin, f"{timeout_seconds:.0f}"] if timeout_bin else []
    try:  # start_new_session: outlive systemd killing our cgroup (KillMode=control-group) to flush
        return subprocess.Popen(
            [*bound, "bash", "-c", script], stdout=fd,
            # detached-spawn: ok — forensics dump runs while the gateway dies; bounded by timeout(1)
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
            close_fds=True).pid
    except OSError:
        return None
    finally:
        with contextlib.suppress(OSError):  # subprocess inherited the fd; drop our handle
            os.close(fd)


def format_context_for_log(ctx: dict[str, Any]) -> str:
    """Render a shutdown context dict as one scannable log line (parent identity, never argv)."""
    parent = ctx.get("parent") or {}
    load_str = f"{load:.2f}" if isinstance(load := ctx.get("loadavg_1m"), (int, float)) else "?"
    extras: list[str] = []
    if ctx.get("takeover_marker") is not None:
        who = 'self' if ctx.get('takeover_marker_for_self') else 'other'
        extras.append(f"takeover_marker_present={who}")
    if ctx.get("planned_stop_marker") is not None:
        extras.append("planned_stop_marker_present=yes")
    if ctx.get("tracer_pid"):
        extras.append(f"tracer_pid={ctx['tracer_pid']}")
    extras_str = (" " + " ".join(extras)) if extras else ""
    return (
        f"signal={ctx.get('signal', '?')} under_systemd={'yes' if ctx.get('under_systemd') else 'no'} "
        f"supervisor={ctx.get('supervisor') or '?'} "
        f"parent_pid={parent.get('pid') or '?'} parent_name={parent.get('name') or '?'} "
        f"loadavg_1m={load_str}{extras_str}"
    )


def context_as_json(ctx: dict[str, Any]) -> str:
    """JSON-serialise a context dict for structured ingestion.  Never raises."""
    try:
        return json.dumps(ctx, default=str, sort_keys=True)
    except (TypeError, ValueError):
        return "{}"


def check_systemd_timing_alignment(
    drain_timeout: float, cron_drain_timeout: float = DEFAULT_GATEWAY_CRON_DRAIN_TIMEOUT
) -> Optional[dict[str, Any]]:
    """At startup, sanity-check that systemd's TimeoutStopSec covers stop. A stale unit file
    (upgraded without re-running ``hermes setup``) can have ``TimeoutStopSec`` below the stop
    budget, so systemd SIGKILLs the cgroup mid-drain (a phantom ``code=killed status=9`` in the
    journal). ``None`` when there is no unit to check (not under systemd, or no unit in this
    process's cgroup); otherwise a dict with ``timeout_stop_sec``/``drain_timeout``/
    ``expected_min``/``mismatch`` plus a ``note`` saying which manager/unit was read (and any
    invocation-mismatch warning). ``timeout_stop_sec`` is ``None`` and ``undeterminable``
    carries the reason when the unit's stop timeout could not be read.
    """
    if not os.environ.get("INVOCATION_ID"):
        return None  # Not running under systemd (or at least not directly)
    # The unit this process runs in, and the manager that owns it. Scanning the
    # cgroup path from the end for the first ".service" would pick
    # "user@0.service" out of a user-slice path — a different unit.
    unit_name, is_user_manager = _systemd_unit_scope_from_cgroup()
    if not unit_name:
        return None
    timeout_us, note = _systemd_timeout_stop_us(unit_name, user_manager=is_user_manager)
    if timeout_us is None:
        # The unit's stop timeout could not be read. The caller logs the
        # reason, so a check that silently disappears leaves a trace.
        return {"unit": unit_name, "timeout_stop_sec": None, "drain_timeout": drain_timeout,
                "cron_drain_timeout": cron_drain_timeout,
                "expected_min": float(resolve_systemd_timeout_stop_sec(drain_timeout, cron_drain_timeout)),
                "mismatch": False, "undeterminable": note, "note": note}
    if timeout_us == _SYSTEMD_STOP_TIMEOUT_UNBOUNDED_US:
        # systemd never SIGKILLs this unit on stop, so the drain always fits.
        timeout_stop_sec = float("inf")
    else:
        timeout_stop_sec = timeout_us / 1_000_000.0
    expected = float(resolve_systemd_timeout_stop_sec(drain_timeout, cron_drain_timeout))
    return {"unit": unit_name, "timeout_stop_sec": timeout_stop_sec, "drain_timeout": drain_timeout,
            "cron_drain_timeout": cron_drain_timeout, "expected_min": expected,
            "mismatch": timeout_stop_sec < expected, "note": note}


def _systemd_unit_scope_from_cgroup() -> tuple[Optional[str], bool]:
    """``(unit_name, is_user_manager)`` for the unit this process runs in.

    ``/proc/self/cgroup`` reads ``0::<path>``, where the path names the
    cgroup the process is in:

    - ``/system.slice/hermes-gateway.service`` — a system manager unit
    - ``/user.slice/user-0.slice/user@0.service/app.slice/hermes-dashboard.service``
      — a user manager unit (the ``user@N.service`` scope belongs to the user
      manager)

    Only the **leaf** unit is returned: scanning the segments from the end for
    the first ``.service`` would pick ``user@0.service`` out of the user-slice
    path above, which is a different unit than the one this process is in.
    """
    unit_name: Optional[str] = None
    segments: list[str] = []
    with contextlib.suppress(OSError), open(_CGROUP_PATH, encoding="utf-8") as fh:
        for line in fh:
            path = line.strip()
            # cgroup v2: "0::<path>"; cgroup v1: "N:<controllers>:<path>".
            # Both have three colon-separated fields. A line without them is
            # not a cgroup entry we can read.
            parts = path.split(":", 2)
            path = parts[2] if len(parts) == 3 else ""
            segments = [s for s in path.split("/") if s]
            if not segments:
                continue
            leaf = segments[-1]
            if leaf.endswith(".service"):
                unit_name = leaf
                break
            # A process in a sub-cgroup of its unit (for example
            # ".../hermes-gateway.service/payload") names the unit in its
            # parent, not in the leaf.
            for seg in reversed(segments[:-1]):
                if seg.endswith(".service"):
                    unit_name = seg
                    break
            if unit_name:
                break
    if unit_name is None:
        return None, False
    is_user = any(seg.startswith("user@") and seg.endswith(".service") for seg in segments)
    return unit_name, is_user


def _systemd_timeout_stop_us(
    unit_name: str, *, user_manager: Optional[bool] = None
) -> tuple[Optional[int], Optional[str]]:
    """``(timeout_us, note)`` for ``unit_name``'s stop timeout in microseconds.

    ``timeout_us`` is ``None`` when the unit's stop timeout cannot be
    determined; ``note`` then says why (for the caller's log).

    ``systemctl show`` exits 0 for a unit that does not exist and then prints
    the manager's **default** ``TimeoutStopSec`` (``DefaultTimeoutStopSec``,
    90s on most systems). Trusting that value makes a non-existent unit look
    like a real one, which is how this check ends up comparing a phantom
    timeout against the drain budget and reporting a mismatch that does not
    exist — or, the other way round, comparing a phantom 90s against a
    60s real timeout and calling it aligned.

    The unit is therefore identified, not guessed:

    - ``LoadState`` must be ``loaded``; every other state
      (``not-found``, ``masked``, ``stub``, ``error``, ``bad-setting``,
      ``merged``) means the manager has no real unit to report, and its
      defaults are not values.
    - only the manager that owns the unit is probed, as derived from this
      process's cgroup path. ``hermes gateway install`` writes a user-level
      unit by default, so probing ``--user`` first — as this used to — reads a
      *shadow* unit whenever the real one is a system unit, and a user-level
      unit that does not exist at all when the real one is a system unit.
      Falling back to the other manager would measure a same-named unit
      there, so it is not done.
    - the unit's ``InvocationID`` is compared with the ``INVOCATION_ID`` of
      this process and a difference is reported in the note. It is not fatal:
      the manager came from this process's own cgroup path, and systemd
      updates the property as the unit starts.
    """
    if user_manager is None:
        user_manager = False
    # Only the manager that owns the unit is probed. Falling back to the other
    # manager would measure a same-named unit there — a shadow unit, or a unit
    # of an entirely different deployment — and compare its timeout against
    # this process's drain budget.
    flags = ["--user"] if user_manager else []
    level = "user" if user_manager else "system"
    notes: list[str] = []
    try:
        result = subprocess.run(
            ["systemctl", *flags, "show", unit_name,
             "--property=TimeoutStopUSec", "--property=LoadState",
             "--property=InvocationID"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=2.0,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return None, f"{level} level unavailable: {exc}"
    if result.returncode != 0:
        return None, f"{level} level returned rc={result.returncode}"
    load_state: Optional[str] = None
    raw_timeout: Optional[str] = None
    invocation_id: Optional[str] = None
    for line in result.stdout.splitlines():
        key, _, value = line.partition("=")
        key = key.strip()
        if key == "LoadState":
            load_state = value.strip()
        elif key == "TimeoutStopUSec":
            raw_timeout = value.strip()
        elif key == "InvocationID":
            invocation_id = value.strip()
    if load_state != "loaded":
        return None, (
            f"{level} level has no loaded unit (LoadState={load_state or '(absent)'}) — "
            "its defaults are not real values"
        )
    # The unit exists at this level. Its ``InvocationID`` should match the
    # ``INVOCATION_ID`` of this process. A mismatch means the unit was
    # reported for a different run; the value is still measured (the manager
    # came from this process's own cgroup path, and systemd updates the
    # property as the unit starts) but the difference is reported.
    own_invocation = os.environ.get("INVOCATION_ID")
    if own_invocation and invocation_id and invocation_id != own_invocation:
        notes.append(
            f"{level} level unit {unit_name} reports invocation {invocation_id} "
            f"rather than this process's {own_invocation}"
        )
    if raw_timeout is None:
        notes.append(f"{level} level unit {unit_name} reports no TimeoutStopUSec")
        return None, "; ".join(notes)
    if raw_timeout.strip().lower() in ("infinity", "inf"):
        # systemd never SIGKILLs on stop when the timeout is unbounded — the
        # drain always fits. Report it as "no limit" rather than
        # "undeterminable": the caller treats a missing value as "cannot
        # check", which for an unbounded unit would hide the very thing the
        # check exists to confirm.
        notes.append(f"{level} level unit has no stop timeout limit")
        return _SYSTEMD_STOP_TIMEOUT_UNBOUNDED_US, "; ".join(notes)
    timeout_us = (
        int(raw_timeout) if raw_timeout.isascii() and raw_timeout.isdigit()
        else parse_systemd_duration_to_us(raw_timeout)
    )
    if timeout_us is None:
        notes.append(
            f"{level} level unit {unit_name} has an unparsable TimeoutStopUSec={raw_timeout!r}"
        )
        return None, "; ".join(notes)
    if timeout_us <= 0:
        notes.append(
            f"{level} level unit {unit_name} reports a non-positive "
            f"TimeoutStopUSec={raw_timeout!r} — treating it as unusable"
        )
        return None, "; ".join(notes)
    notes.append(f"{level} level unit {unit_name}")
    return timeout_us, "; ".join(notes)


def parse_systemd_duration_to_us(raw: str) -> Optional[int]:
    """Parse 'TimeoutStopUSec=1min 30s' / '90s' style values to microseconds. Covers us, ms, s, min,
    h, d, w, month, y; a bare number is seconds. None on anything unexpected; never raises. Public: also consumed by
    hermes_cli.gateway's restart-wait sizing.
    """
    if not raw:
        return None
    units = {"us": 1, "ms": 1_000, "s": 1_000_000, "sec": 1_000_000,
             "min": 60_000_000, "h": 3_600_000_000, "hr": 3_600_000_000,
             # Fixed systemd time-util.h constants, not variable calendar months/years.
             "d": 86_400_000_000, "w": 604_800_000_000,
             "month": 2_629_800_000_000, "y": 31_557_600_000_000}
    total_us, token, digits = 0, "", ""

    def _flush() -> bool:  # fold the pending digits/token pair into total_us
        nonlocal total_us, token, digits
        multiplier = units.get(token.lower()) if token else 1_000_000
        if multiplier is None or not digits:
            return False
        try:
            total_us += int(float(digits) * multiplier)
        except (ValueError, OverflowError):
            return False
        digits = token = ""
        return True
    for ch in raw + " ":
        if ch.isdigit() or ch == ".":
            if token and not _flush():  # a digit after a unit ends the previous number
                return None
            digits += ch
        elif ch.isalpha():
            token += ch
        elif digits and not _flush():
            return None
    return total_us if total_us > 0 else None

