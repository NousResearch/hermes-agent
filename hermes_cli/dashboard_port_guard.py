"""Pre-load port conflict check, safe stale-dashboard takeover, and launchd plist hygiene.

Running the port check BEFORE ``_dashboard_prepare_runtime()`` and importing
``hermes_cli.web_server`` prevents a launchd KeepAlive restart loop from loading
FastAPI, plugins, MCP discovery, and every profile on every failed attempt.

Safety invariants:
  * Never signal a process unless BOTH (a) it is proven to own the listening TCP socket on
    the exact ``(host, port)`` AND (b) it is owned by the same OS user, matches the recorded
    ``create_time`` incarnation, AND is a Hermes dashboard/serve process.
  * Re-verify exact ``(pid, create_time)`` and Hermes identity immediately before ``SIGTERM``
    and again immediately before ``SIGKILL`` (prevents PID-recycling mis-kills).
  * Foreign or ambiguous port holders exit immediately with the canonical
    ``BACKEND_PORT_IN_USE`` sentinel and exit code without loading Hermes or signaling anyone.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import logging
import os
import plistlib
import re
import signal
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence
from xml.sax.saxutils import escape as xml_escape

from hermes_cli.url_utils import format_url_host

logger = logging.getLogger(__name__)

_MIN_DASHBOARD_THROTTLE_INTERVAL_S = 30
_DEFAULT_TAKEOVER_TERM_GRACE_S = 5.0
_DEFAULT_PORT_FREE_WAIT_S = 3.0
_HEALTH_PROBE_TIMEOUT_S = 1.5

# Env var name patterns and CLI flags that must never be persisted in plaintext inside a launchd plist.
_PLIST_SECRET_KEY_RE = re.compile(
    r"(secret|token|password|passwd|api[_-]?key|private[_-]?key|bearer|credential|auth[_-]?pass)",
    re.IGNORECASE,
)
_PLIST_SECRET_ARG_RE = re.compile(
    r"^--?[a-z0-9_-]*(?:secret|token|password|passwd|api[-_]?key|private[-_]?key)(?:=(.+))?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DashboardPortOwner:
    """Verified same-user Hermes dashboard/serve holder on a bound (host, port)."""

    pid: int
    create_time: float
    source: str  # "host_rendezvous" | "spawn_ledger"
    healthy: bool


def _normalize_ip(host: str) -> Optional[str]:
    h = (host or "").strip().strip("[]")
    if not h or h == "*":
        return "0.0.0.0"
    if h.lower() == "localhost":
        return "127.0.0.1"
    try:
        return str(ipaddress.ip_address(h))
    except ValueError:
        return None


def _listener_matches_target(listener_ip: str, target_host: str) -> bool:
    """True when a LISTEN socket on *listener_ip* conflicts with binding *target_host*."""
    lip = _normalize_ip(listener_ip)
    tip = _normalize_ip(target_host)
    if lip is None or tip is None:
        return listener_ip == target_host
    if lip in ("0.0.0.0", "::") or tip in ("0.0.0.0", "::"):
        return True
    return lip == tip


def _is_same_os_user(pid: int) -> bool:
    """True when *pid* exists and belongs to the current OS user (POSIX)."""
    if sys.platform == "win32":
        return True
    try:
        import psutil
    except ImportError:
        return False
    try:
        proc = psutil.Process(pid)
        uids = proc.uids()
        return uids.real == os.getuid()  # windows-footgun: ok — guarded by win32 check above
    except (psutil.Error, OSError, AttributeError):
        return False


def _probe_hermes_health(host: str, port: int, *, timeout: float = _HEALTH_PROBE_TIMEOUT_S) -> bool:
    """Lightweight GET /api/health probe confirming a Hermes dashboard/serve listener (no proxies)."""
    dial = "127.0.0.1" if host in ("0.0.0.0", "::", "*", "", "localhost") else host
    url = f"http://{format_url_host(dial)}:{port}/api/health"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, method="GET")
    try:
        with opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            payload = json.loads(resp.read(16384).decode("utf-8", "replace"))
            return isinstance(payload, dict) and payload.get("ok") is True and "version" in payload
    except (OSError, ValueError, TypeError):
        return False


def _pid_holds_endpoint(pid: int, host: str, port: int) -> bool:
    """True when *pid* holds a LISTEN socket on *(host, port)* (exact IP/wildcard match)."""
    try:
        import psutil
    except ImportError:
        return False
    try:
        conns = psutil.Process(pid).net_connections(kind="inet")
    except (psutil.Error, OSError):
        return False
    return any(
        c.status == psutil.CONN_LISTEN
        and c.laddr
        and int(c.laddr.port) == int(port)
        and _listener_matches_target(str(c.laddr.ip), host)
        for c in conns
    )


def _pid_is_hermes_dashboard(pid: int, create_time: float) -> bool:
    """True while *pid* is alive, matches *create_time*, is our OS user, and is Hermes dashboard/serve."""
    from hermes_cli.process_identity import _pid_alive_matches

    if pid <= 1 or pid == os.getpid():
        return False
    if _pid_alive_matches(pid, create_time) is not True:
        return False
    if not _is_same_os_user(pid):
        return False
    try:
        import psutil

        cmdline = psutil.Process(pid).cmdline() or []
    except (ImportError, OSError):
        return False
    joined = " ".join(str(a) for a in cmdline if a)
    if not joined:
        return False
    try:
        from hermes_cli.update_cmd import _hermes_holder_subcommand

        if _hermes_holder_subcommand(joined) in ("dashboard", "serve"):
            return True
    except (ImportError, OSError, ValueError):
        return False
    return False


def _find_hermes_dashboard_owner(host: str, port: int) -> Optional[DashboardPortOwner]:
    """Identify a proven same-user Hermes dashboard holding *(host, port)*, or ``None``.

    Fail-closed rules (foreign or ambiguous listeners always return ``None``):
      1. The candidate PID must hold a TCP LISTEN socket on the exact *(host, port)*.
      2. The candidate must carry a non-None ``create_time`` matching its live incarnation AND
         belong to the current OS user AND match a Hermes dashboard/serve command line (or prove
         exact PID ownership via authenticated ``/api/host/identity``).
    """
    from gateway import host_rendezvous as hr

    my_pid = os.getpid()
    healthy = _probe_hermes_health(host, port)

    record = hr.read_record(hr.ROLE_SERVE, include_stale=True)
    if (
        record is not None
        and record.pid != my_pid
        and record.create_time is not None
        and _listener_matches_target(record.host, host)
        and record.port == port
        and _pid_holds_endpoint(record.pid, host, port)
        and hr.liveness_is_proven(record)
        and _is_same_os_user(record.pid)
    ):
        identity = hr.probe_owner(record, timeout=1.5)
        proven_hermes = (
            (identity is not None and identity.get("pid") == record.pid)
            or (_pid_is_hermes_dashboard(record.pid, record.create_time) and healthy)
        )
        if proven_hermes:
            return DashboardPortOwner(
                pid=record.pid,
                create_time=float(record.create_time),
                source="host_rendezvous",
                healthy=healthy,
            )

    try:
        from hermes_cli.process_identity import ledger_entries
    except ImportError:
        return None
    for entry in ledger_entries(verified_only=True):
        if entry.get("purpose") not in ("dashboard", "serve"):
            continue
        pid = entry.get("pid")
        raw_ct = entry.get("create_time")
        if not isinstance(pid, int) or pid <= 1 or pid == my_pid or not isinstance(raw_ct, (int, float)):
            continue
        raw_detail = entry.get("detail")
        detail = raw_detail if isinstance(raw_detail, dict) else {}
        if detail.get("port") is not None and int(detail["port"]) != int(port):
            continue
        ct = float(raw_ct)
        if _pid_holds_endpoint(pid, host, port) and _pid_is_hermes_dashboard(pid, ct):
            return DashboardPortOwner(
                pid=pid,
                create_time=ct,
                source="spawn_ledger",
                healthy=healthy,
            )
    return None


def _pid_still_matches(pid: int, create_time: float) -> bool:
    """True while *pid* is still alive as the exact same incarnation."""
    from hermes_cli.process_identity import _pid_alive_matches

    return _pid_alive_matches(pid, create_time) is True


def _terminate_old_dashboard(
    owner: DashboardPortOwner,
    *,
    term_grace_s: float = _DEFAULT_TAKEOVER_TERM_GRACE_S,
) -> bool:
    """Cleanly stop *owner* (SIGTERM -> bounded wait -> SIGKILL), re-verifying incarnation before each signal."""
    if not _pid_still_matches(owner.pid, owner.create_time) or not _is_same_os_user(owner.pid):
        return True
    try:
        os.kill(owner.pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except OSError as exc:
        logger.warning("Could not SIGTERM old Hermes dashboard PID %d: %s", owner.pid, exc)
        return False

    deadline = time.monotonic() + max(0.0, term_grace_s)
    while time.monotonic() < deadline:
        if not _pid_still_matches(owner.pid, owner.create_time):
            return True
        time.sleep(0.05)

    # Re-verify exact incarnation and OS user right before SIGKILL (prevents PID recycling).
    if sys.platform != "win32" and _pid_still_matches(owner.pid, owner.create_time) and _is_same_os_user(owner.pid):
        try:
            os.kill(owner.pid, signal.SIGKILL)  # windows-footgun: ok — guarded by win32 check
        except ProcessLookupError:
            return True
        except OSError as exc:
            logger.warning("Could not SIGKILL old Hermes dashboard PID %d: %s", owner.pid, exc)
            return False
        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            if not _pid_still_matches(owner.pid, owner.create_time):
                return True
            time.sleep(0.05)
    return not _pid_still_matches(owner.pid, owner.create_time)


def _wait_for_port_free(host: str, port: int, *, timeout_s: float = _DEFAULT_PORT_FREE_WAIT_S) -> bool:
    """Poll until ``_port_bind_conflict(host, port)`` clears."""
    from hermes_cli.web_server_lifecycle import _port_bind_conflict

    deadline = time.monotonic() + max(0.0, timeout_s)
    while time.monotonic() < deadline:
        if not _port_bind_conflict(host, port):
            return True
        time.sleep(0.05)
    return not _port_bind_conflict(host, port)


def _is_supervised_dashboard_launch(external_supervisor: bool = False) -> bool:
    """True when launched under a service supervisor (launchd/systemd/s6) rather than interactive CLI."""
    if external_supervisor:
        return True
    if os.environ.get("HERMES_SUPERVISED_CHILD") == "1":
        return True
    if os.environ.get("XPC_SERVICE_NAME", "").startswith("ai.hermes."):
        return True
    return False


def preflight_dashboard_port(
    host: str,
    port: int,
    *,
    headless: bool = False,
    isolated: bool = False,
    replace: bool = False,
    external_supervisor: bool = False,
    term_grace_s: float = _DEFAULT_TAKEOVER_TERM_GRACE_S,
) -> None:
    """Lightweight pre-load port guard called BEFORE plugins, MCP, or ``web_server`` import.

    - Port 0 or free port: returns immediately with zero extra work.
    - Port occupied by a proven old Hermes dashboard owned by this OS user when replacing,
      supervised, or stale/unhealthy: cleanly terminates the old process and takes over once
      the port is released.
    - Port occupied by this home's gateway or a foreign/unverified process: prints the canonical
      sentinel + hint and exits immediately (78 for gateway, 75 for foreign) without heavy imports.
    """
    if not port:
        return
    from hermes_cli.web_server_lifecycle import _port_bind_conflict, _report_port_in_use

    if not _port_bind_conflict(host, port):
        return

    from hermes_cli.web_server_port_holder import gateway_holding_port, gateway_port_after_migration

    if gateway_holding_port(port, host=host) is not None or gateway_port_after_migration(port) is not None:
        raise SystemExit(_report_port_in_use(host, port, headless=headless))

    supervised = _is_supervised_dashboard_launch(external_supervisor)
    should_takeover = replace or supervised or (not isolated)
    if should_takeover:
        owner = _find_hermes_dashboard_owner(host, port)
        if owner is not None and (replace or supervised or not owner.healthy):
            logger.warning(
                "Port %d on %s is held by old Hermes dashboard PID %d (source=%s, healthy=%s); "
                "terminating cleanly to take over.",
                port, host, owner.pid, owner.source, owner.healthy,
            )
            stopped = _terminate_old_dashboard(owner, term_grace_s=term_grace_s)
            if stopped and _wait_for_port_free(host, port):
                from gateway import host_rendezvous as hr

                with contextlib.suppress(OSError, ValueError):
                    hr.discard_dead_record(hr.ROLE_SERVE)
                return

    raise SystemExit(_report_port_in_use(host, port, headless=headless))


def audit_launchd_plist_secrets(plist_bytes: bytes) -> list[str]:
    """Return any secret-like ``EnvironmentVariables`` keys or ``ProgramArguments`` flags in a plist.

    Secrets belong in ``0o600`` ``.env`` files or the OS keychain/vault, never plaintext plists.
    """
    try:
        data = plistlib.loads(plist_bytes)
    except (plistlib.InvalidFileException, ValueError, TypeError, OSError):
        return []
    if not isinstance(data, dict):
        return []
    findings: list[str] = []
    env = data.get("EnvironmentVariables")
    if isinstance(env, dict):
        for key, value in env.items():
            if isinstance(key, str) and value and _PLIST_SECRET_KEY_RE.search(key):
                findings.append(str(key))
    argv = data.get("ProgramArguments")
    if isinstance(argv, list):
        for idx, item in enumerate(argv):
            if not isinstance(item, str):
                continue
            match = _PLIST_SECRET_ARG_RE.match(item)
            if match and (match.group(1) or idx + 1 < len(argv)):
                findings.append(f"argv:{item.split('=', 1)[0]}")
    return sorted(findings)


def generate_dashboard_launchd_plist(
    *,
    program_arguments: Sequence[str],
    working_directory: Path,
    stdout_log: Path,
    stderr_log: Path,
    label: str = "ai.hermes.dashboard",
    path_env: str = "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
    extra_env: Optional[Mapping[str, str]] = None,
    throttle_interval: int = _MIN_DASHBOARD_THROTTLE_INTERVAL_S,
    nofile_soft: int = 65536,
    nofile_hard: int = 92260,
) -> str:
    """Build a hardened macOS launchd plist for ``hermes dashboard`` / ``serve``.

    Enforces:
      * ``KeepAlive.SuccessfulExit = false`` (clean exits do not respawn).
      * ``ThrottleInterval >= 30`` (prevents 10s crash-loop storms).
      * ``HERMES_SUPERVISED_CHILD = 1`` (enables clean takeover of stale unmanaged dashboards).
      * Secret hygiene: refuses secret-looking keys in ``extra_env`` OR ``program_arguments``.
    """
    env_map: dict[str, str] = {
        "PATH": path_env,
        "HERMES_SUPERVISED_CHILD": "1",
    }
    if extra_env:
        for key, value in extra_env.items():
            if _PLIST_SECRET_KEY_RE.search(key):
                raise ValueError(
                    f"Refusing to embed secret environment variable {key!r} in launchd plist; "
                    "store credentials in the profile's .env (mode 0600) or credential vault instead."
                )
            env_map[str(key)] = str(value)

    argv_list = [str(a) for a in program_arguments]
    for arg in argv_list:
        if _PLIST_SECRET_ARG_RE.match(arg):
            raise ValueError(
                f"Refusing to embed secret CLI flag {arg.split('=', 1)[0]!r} in launchd plist; "
                "store credentials in the profile's .env (mode 0600) or credential vault instead."
            )

    effective_throttle = max(int(throttle_interval), _MIN_DASHBOARD_THROTTLE_INTERVAL_S)
    args_xml = "\n        ".join(f"<string>{xml_escape(a)}</string>" for a in argv_list)
    env_xml = "\n        ".join(
        f"<key>{xml_escape(k)}</key>\n        <string>{xml_escape(v)}</string>"
        for k, v in env_map.items()
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{xml_escape(label)}</string>
    <key>ProgramArguments</key>
    <array>
        {args_xml}
    </array>
    <key>WorkingDirectory</key>
    <string>{xml_escape(str(working_directory))}</string>
    <key>EnvironmentVariables</key>
    <dict>
        {env_xml}
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>ThrottleInterval</key>
    <integer>{effective_throttle}</integer>
    <key>SoftResourceLimits</key>
    <dict>
        <key>NumberOfFiles</key>
        <integer>{int(nofile_soft)}</integer>
    </dict>
    <key>HardResourceLimits</key>
    <dict>
        <key>NumberOfFiles</key>
        <integer>{int(nofile_hard)}</integer>
    </dict>
    <key>StandardOutPath</key>
    <string>{xml_escape(str(stdout_log))}</string>
    <key>StandardErrorPath</key>
    <string>{xml_escape(str(stderr_log))}</string>
</dict>
</plist>
"""
