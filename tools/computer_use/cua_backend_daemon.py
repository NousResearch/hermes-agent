"""Private embedded cua-driver daemon for non-standard permission modes, plus the macOS CuaDriver.app identity
checks its launch path depends on. Config/policy helpers are looked up lazily through the facade."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from tools.computer_use import cua_backend_driver as _driver
from tools.computer_use.permissions import CUA_DRIVER_BUNDLE_ID
from hermes_cli.process_identity import release_process_group_once_empty, spawn_owned
from hermes_platform.host import facts
from pm.filesystem import lock_fd

logger = logging.getLogger("tools.computer_use.cua_backend")

# The only bundle identity the private daemon may launch through, and the teams that sign official
# releases: Cua's own teams plus Nous Research, which re-signs the CuaDriver.app bundled inside
# Hermes Agent.app. Exact matches only: a suffixed identifier or other team is an impostor.
_CUA_DRIVER_TEAM_IDS = ("4YEC26S9KF", "YCK386LBJ7", "763K57MW7Z")
_QUIET_ERRORS = (OSError, subprocess.SubprocessError)

def _cb():
    """Facade module (config/policy helpers), looked up lazily to avoid the import cycle."""
    from tools.computer_use import cua_backend
    return cua_backend

def _resolve_cua_driver_app_path(driver_cmd: str) -> Optional[str]:
    """Return the CuaDriver.app bundle that CARRIES *driver_cmd*, if any. Derived from the resolved binary path
    only — no /Applications fallback, which could be a DIFFERENT install than the one the manifest resolved,
    running code the resolution chain never validated."""
    head, marker, _ = os.path.realpath(driver_cmd).partition(".app/Contents/MacOS/")
    executable = os.path.join(head + ".app", "Contents", "MacOS", "cua-driver")
    return head + ".app" if marker and os.path.isfile(executable) and os.access(executable, os.X_OK) else None

def _validate_cua_driver_app_signature(app_path: str, *, timeout: float = 15) -> None:
    """Fail closed unless *app_path* is the genuinely-signed CuaDriver.app. ``/usr/bin/open`` hands LaunchServices
    whatever bundle sits at the path, so ``codesign -dv`` must report EXACTLY ``Identifier=com.trycua.driver`` and
    an expected TeamIdentifier. ``computer_use.allow_unsigned_driver: true`` relaxes the team check only for
    unsigned/ad-hoc builds (``TeamIdentifier=not set``); it never allows a bundle signed by an unrecognised team.
    Raises RuntimeError on any mismatch or when codesign is unavailable/fails."""
    codesign = shutil.which("codesign")
    if not codesign:
        raise RuntimeError("codesign is required to verify CuaDriver.app before launching it.")
    try:
        proc = _cb()._run_quiet([codesign, "-dv", app_path], timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"could not verify CuaDriver.app signature: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"CuaDriver.app at {app_path} is not code-signed; refusing to launch it ({(proc.stderr or '').strip()})")
    parts = [line.partition("=") for line in (proc.stderr or "").splitlines()]  # codesign -dv reports on stderr
    fields = {k.strip(): v.strip() for k, sep, v in reversed(parts) if sep}  # first occurrence of a key wins
    identifier, team = fields.get("Identifier", ""), fields.get("TeamIdentifier", "")
    if identifier != CUA_DRIVER_BUNDLE_ID:
        raise RuntimeError(f"CuaDriver.app at {app_path} has identifier {identifier!r}, expected {CUA_DRIVER_BUNDLE_ID!r}; "
                           "refusing to launch it.")
    if team in _CUA_DRIVER_TEAM_IDS:
        return
    if team in ("", "not set"):  # an unsigned/ad-hoc local build: the opt-in is exactly what applies
        if _cb()._computer_use_cfg().get("allow_unsigned_driver") is True:
            return
        raise RuntimeError(f"CuaDriver.app at {app_path} is not signed by team (TeamIdentifier=not set): an "
                           "unsigned/ad-hoc build; refusing to launch it. If you built it yourself, set computer_use.allow_unsigned_driver: true in "
                           "config.yaml to allow unsigned driver builds, or install an officially-signed driver.")
    raise RuntimeError(f"CuaDriver.app at {app_path} is signed by team {team!r}, expected one of {_CUA_DRIVER_TEAM_IDS!r}; "
                       "refusing to launch it. computer_use.allow_unsigned_driver does not apply to this case: it "
                       "only covers unsigned/ad-hoc builds (TeamIdentifier=not set), never a bundle signed by an "
                       "unrecognised team. Use an officially-signed driver build, or re-sign your local build "
                       "ad-hoc (codesign --force --sign - <CuaDriver.app>) and set computer_use.allow_unsigned_driver: true.")

def _embedded_daemon_spawn_command(driver_cmd: str, serve_args: list[str], *, platform: str,
                                   app_path: Optional[str] = None) -> list[str]:
    """Build the private-daemon launch while preserving macOS TCC identity."""
    if platform != "darwin":
        return [driver_cmd, *serve_args]
    resolved_app = app_path or _resolve_cua_driver_app_path(driver_cmd)
    if not resolved_app:
        raise RuntimeError("CuaDriver.app is required for private computer-use sessions on macOS. Run `hermes computer-use install` to restore it.")
    _validate_cua_driver_app_signature(resolved_app)
    return ["/usr/bin/open", "-n", "-g", "-a", resolved_app, "--args", *serve_args]


_STANDARD_DAEMON_START_TIMEOUT_SECONDS = 15.0


def _standard_daemon_running(driver_cmd: str, env: dict[str, str], remaining: float) -> bool:
    """``cua-driver status`` exits 0 while a daemon answers on the default socket (at most 3 s, or *remaining*)."""
    probe = _cb()._run_quiet([driver_cmd, "status"], timeout=min(3.0, remaining), env=env, swallow=_QUIET_ERRORS)
    return probe is not None and probe.returncode == 0


# Where cua-driver's own `mcp` / `permissions` relaunch looks when no daemon answers on the default socket:
# hardcoded in the CLI (cua-driver-rs 0.52.0 `bundle::app_bundle_path`), with no flag or env override.
_DRIVER_FALLBACK_APP = "/Applications/CuaDriver.app"


def ensure_standard_daemon_from_pinned_app(driver_cmd: Optional[str]) -> bool:
    """macOS standard mode: start the shared daemon from the CuaDriver.app that carries *driver_cmd*.

    Standard sessions and explicit grants need a daemon. When none is running the driver's fallback
    hardcodes ``/Applications/CuaDriver.app``. Read-only diagnostics use ``diagnostic_target`` instead. Hermes
    installs the pinned bundle under ``~/.hermes/tools/``, so on a Mac without an ``/Applications`` copy every call
    fails (#159687), and a different-version ``/Applications`` copy starts a daemon with the wrong contract
    (#142314). Starting the pinned bundle's daemon first means the driver finds it running and never reaches its
    own fallback. TCC grants are keyed to ``com.trycua.driver`` and its signing requirement, not the bundle path.

    Returns True when this call started the daemon. Anything else (not macOS, a driver outside an app bundle, a
    daemon already running, an unverifiable signature, a start that times out) leaves the driver's own behaviour
    unchanged, so this never makes a working setup fail. Why no daemon answers, if so, is kept for this
    thread's :func:`start_standard_daemon`.
    """
    started, _start_outcome.failure = _start_standard_daemon(driver_cmd)
    return started


_start_outcome = threading.local()  # the calling thread's last start: per invocation, never shared


def start_standard_daemon(driver_cmd: Optional[str]) -> str:
    """A standard-mode session's start of the shared daemon (:func:`ensure_standard_daemon_from_pinned_app`):
    returns why no daemon from the pinned bundle answers, or ``""``. The result belongs to this invocation
    alone; the session surfaces it only if its connection then fails (see :func:`connect_failure_reason`)."""
    _start_outcome.failure = ""
    ensure_standard_daemon_from_pinned_app(driver_cmd)
    return getattr(_start_outcome, "failure", "")


def connect_failure_reason(driver_cmd: Optional[str], start_failure: str) -> str:
    """After ``cua-driver mcp`` failed to connect: *start_failure* when it still explains that, i.e. there is no
    ``/Applications`` copy for the driver's own relaunch and, rechecked now, no daemon answers; else ``""``.

    ``cua-driver mcp`` uses whatever daemon listens on the default socket and only when none does relaunches
    ``/Applications/CuaDriver.app`` (#167160), which fails opaquely ("launching /Applications/CuaDriver.app
    exited Some(1)") on a Mac with only the app bundled in Hermes Agent.app. A daemon that became ready late is
    not blamed: the listener is rechecked."""
    if not driver_cmd or not start_failure or os.path.isdir(_DRIVER_FALLBACK_APP):
        return ""
    if _standard_daemon_running(driver_cmd, _cb().sanitized_cua_driver_env(), 3.0):
        return ""
    return start_failure


# A PRIVATE argv sentinel of cua-driver (platform-macos/src/tools/check_permissions.rs PERMISSIONS_HOST_REQUEST_ARG),
# with the host's result-file rules (cli.rs run_permissions_host_request_if_requested). Identical in 0.52.0 and the
# pinned 0.82.1; re-validate both on every pin bump (test_permission_host_sentinel_is_validated_for_the_pinned_driver).
_PERMISSIONS_HOST_ARG = "__permissions-host-request"
PERMISSIONS_HOST_VALIDATED_VERSIONS = ("0.52.0", "0.76.3", "0.82.1")


def _darwin_user_temp_dir() -> str:
    """Get the user's Darwin temp dir independently of a process-specific TMPDIR."""
    done = _cb()._run_quiet(["/usr/bin/getconf", "DARWIN_USER_TEMP_DIR"], timeout=5, swallow=_QUIET_ERRORS)
    return (getattr(done, "stdout", "") or "").strip() if done is not None and done.returncode == 0 else ""


def diagnostic_target(driver_cmd: str) -> tuple[Optional[str], Optional[str]]:
    """Return (one-shot app, existing socket) for a bundled Mac driver, neither for other drivers.

    A private session doesn't listen on the default socket. Never bootstrap a second, shared
    runtime just to inspect it. A shared daemon's socket selects the target; the MCP proxy
    must also pass --embedded to prevent auto-launch if the daemon exits after status.
    """
    if facts.os_family() != "darwin" or not (app := _resolve_cua_driver_app_path(driver_cmd)):
        return None, None
    status = _cb()._run_quiet([driver_cmd, "status"], timeout=3, env=_cb().sanitized_cua_driver_env(),
                              swallow=_QUIET_ERRORS)
    if status is not None and status.returncode == 0:
        match = re.search(r"^\s*socket: (/.+)$", status.stdout or "", re.MULTILINE)
        if match:
            return None, match[1]
    _validate_cua_driver_app_signature(app, timeout=5)
    return app, None


def run_bundled_permission_host(app_path: str, *, probe_direct_capture: bool = False, status_only: bool = False,
                                timeout: float = 200.0) -> Optional[dict[str, Any]]:
    """Run the pinned bundle's own permission host, as ``cua-driver permissions grant`` does with its
    hardcoded ``/Applications/CuaDriver.app`` (cli.rs ``launchservices_permission_host``, 0.52.0 through 0.82.1):
    ``open -n -W -g <app> --args __permissions-host-request --result-file <file>``. LaunchServices starts the
    app as its own responsible process. ``--status-only`` reads its grants without asking for them; the
    explicit grant flow requests the next missing grant and then verifies capture. The host accepts
    any CuaDriver.app location but only a ``cua-driver-permissions-*.json`` result file directly in ITS
    temporary directory, which for an app LaunchServices starts is the user's Darwin temp dir. Returns the
    host's ``structuredContent`` or None (with a logged reason)."""
    temp_dir = _darwin_user_temp_dir()
    if not temp_dir:
        logger.warning("cannot find the macOS per-user temp dir (getconf DARWIN_USER_TEMP_DIR) for the cua-driver "
                       "permission host")
        return None
    result_file = os.path.join(temp_dir, f"cua-driver-permissions-{os.getpid()}-{uuid.uuid4().hex}.json")
    try:
        os.close(os.open(result_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except OSError as exc:
        logger.warning("cannot create the cua-driver permission result file %s: %s", result_file, exc)
        return None
    try:
        # open can forward Hermes' private TMPDIR. The host rejects results outside its own
        # temp directory, so give it the same Darwin directory we used to create the file.
        argv = ["/usr/bin/open", "-n", "-W", "-g", app_path, "--env", f"TMPDIR={temp_dir}",
                "--args", _PERMISSIONS_HOST_ARG, "--result-file", result_file]
        if status_only:
            argv.append("--status-only")
        elif probe_direct_capture:
            argv.append("--probe-direct-capture")
        done = _cb()._run_quiet(argv, timeout=timeout, env=_cb().sanitized_cua_driver_env(), swallow=_QUIET_ERRORS)
        if done is None or done.returncode != 0:
            logger.warning("the cua-driver permission host in %s failed: %s", app_path,
                           (getattr(done, "stderr", "") or "").strip() or "no result")
            return None
        with open(result_file, encoding="utf-8-sig") as fh:
            status = json.load(fh).get("structuredContent")
        return status if isinstance(status, dict) else None
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("the cua-driver permission host in %s returned no status: %s", app_path, exc)
        return None
    finally:
        with contextlib.suppress(OSError):
            os.unlink(result_file)


def bundled_permission_host_app(driver_cmd: Optional[str]) -> Optional[str]:
    """The pinned CuaDriver.app to run the permission host from, when ``cua-driver permissions grant`` cannot:
    macOS with no ``/Applications`` copy (the CLI always opens that path). Raises RuntimeError when the bundle's
    signature does not verify; None when the CLI should run as before."""
    if facts.os_family() != "darwin" or not driver_cmd or os.path.isdir(_DRIVER_FALLBACK_APP):
        return None
    app_path = _resolve_cua_driver_app_path(driver_cmd)
    if app_path:
        _validate_cua_driver_app_signature(app_path, timeout=15)
    return app_path


def _start_standard_daemon(driver_cmd: Optional[str]) -> tuple[bool, str]:
    """``(started, failure)``: *failure* is empty when a daemon from the pinned bundle answers (started now or
    already running) or nothing applies (not macOS, a driver outside an app bundle); otherwise why none answers."""
    if facts.os_family() != "darwin" or not driver_cmd:
        return False, ""
    # ONE budget for every probe, the launch and the readiness poll: callers (the 30 s session startup) still
    # need time for manifest discovery and the MCP handshake after this returns.
    deadline = time.monotonic() + _STANDARD_DAEMON_START_TIMEOUT_SECONDS

    def left() -> float:
        return deadline - time.monotonic()

    app_path = _resolve_cua_driver_app_path(driver_cmd)
    if not app_path:
        return False, ""
    env = _cb().sanitized_cua_driver_env()
    if _standard_daemon_running(driver_cmd, env, left()):
        return False, ""
    try:
        _validate_cua_driver_app_signature(app_path, timeout=left())
    except RuntimeError as exc:
        logger.warning("not starting the cua-driver daemon from %s: %s", app_path, exc)
        return False, str(exc)
    # The ``--help`` overlay probe keeps its own 3 s cap (cached per driver), so it needs that much budget left,
    # and ``open`` is never started once the budget is spent: a daemon launched past it races the caller.
    if left() < 3.0:
        logger.warning("not starting the cua-driver daemon from %s: its %.0fs start budget is spent", app_path,
                       _STANDARD_DAEMON_START_TIMEOUT_SECONDS)
        return False, f"checking {app_path} used up its {_STANDARD_DAEMON_START_TIMEOUT_SECONDS:.0f}s start budget"
    serve_args = _driver._mcp_args_with_overlay_flag(["serve"], driver_cmd=driver_cmd)
    if (remaining := left()) <= 0:
        return False, f"checking {app_path} used up its {_STANDARD_DAEMON_START_TIMEOUT_SECONDS:.0f}s start budget"
    # With --no-overlay, cua-driver 0.82.1 joins its worker after setup instead of running AppKit.
    # The guide's final orderOut: can then leave a frozen “All set” panel. Keep the TCC gate and
    # System Settings prompts, but tell LaunchServices not to show the driver's own guide window.
    panel_env = ["--env", "CUA_DRIVER_RS_PERMISSIONS_PANEL=0"] if "--no-overlay" in serve_args else []
    launched = _cb()._run_quiet(["/usr/bin/open", "-n", "-g", "-a", app_path, *panel_env, "--args", *serve_args],
                                timeout=remaining, env=env, swallow=_QUIET_ERRORS)
    if launched is None or launched.returncode != 0:
        reason = (getattr(launched, "stderr", "") or "").strip() or "open failed"
        logger.warning("could not launch the cua-driver daemon from %s: %s", app_path, reason)
        return False, f"could not launch {app_path} ({reason})"
    while (remaining := left()) > 0:
        if _standard_daemon_running(driver_cmd, env, remaining):
            logger.info("started the cua-driver daemon from %s", app_path)
            return True, ""
        if (remaining := left()) <= 0:
            break
        time.sleep(min(0.1, remaining))
    logger.warning("the cua-driver daemon from %s did not become ready within %.0fs", app_path,
                   _STANDARD_DAEMON_START_TIMEOUT_SECONDS)
    return False, f"the daemon from {app_path} did not answer within {_STANDARD_DAEMON_START_TIMEOUT_SECONDS:.0f}s"

def _wait_or_kill(process: Any) -> None:
    """Wait 5s for a graceful exit, then terminate (2s), then kill."""
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2.0)


_TOKEN = re.compile(r"[0-9a-f]{12}")


def _uid() -> int:
    return os.getuid()  # windows-footgun: ok — only reached on macOS (and POSIX tests)


def _socket_for(token: str) -> str:
    return os.path.join(tempfile.gettempdir(), f"hc-{token}.sock")


def _owner_dir() -> Optional[str]:
    """This user's private marker directory (0700, ours, not a symlink); None when it cannot be made so."""
    path = os.path.join(tempfile.gettempdir(), f"hermes-cua-owners-{_uid()}")
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except OSError:
        return None
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return path if stat.S_ISDIR(st.st_mode) and st.st_uid == _uid() and not st.st_mode & 0o077 else None


def _owner_lock(marker: str, *, create: bool) -> Optional[int]:
    """Hold *marker*'s OS byte lock (freed by the OS when the holder dies, however it dies); the descriptor, or
    None when another holder has it or the file is not our own regular file. Never follows a symlink."""
    flags = os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT | os.O_EXCL if create else 0)
    try:
        fd = os.open(marker, flags, 0o600)
    except OSError:
        return None
    with contextlib.suppress(OSError):
        st = os.fstat(fd)
        if (stat.S_ISREG(st.st_mode) and st.st_uid == _uid() and lock_fd(fd, wait=False)
                and os.path.samestat(st, os.lstat(marker))):  # a reaper may have unlinked it while we waited
            return fd
    os.close(fd)
    return None


def _socket_listening(path: str) -> Optional[bool]:
    """True when something accepts on *path*, False when nothing can (refused / gone), None when unknown."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        try:
            probe.connect(path)
        except (ConnectionRefusedError, FileNotFoundError):
            return False
        except OSError:
            return None
        return True


def _retire_socket(driver_cmd: str, env: dict[str, str], path: str) -> bool:
    """Stop the daemon on our own socket *path* and remove the socket; True once nothing serves it."""
    try:
        before = os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if not stat.S_ISSOCK(before.st_mode) or before.st_uid != _uid():
        return False
    if _socket_listening(path) is not False:
        stopped = _cb()._run_quiet([driver_cmd, "stop", "--socket", path], timeout=3.0, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, env=env, swallow=_QUIET_ERRORS)
        if stopped is None or stopped.returncode != 0:
            return False
        deadline = time.monotonic() + 3.0
        while _socket_listening(path) is not False and time.monotonic() < deadline:
            time.sleep(0.1)
    try:
        after = os.lstat(path)
    except FileNotFoundError:
        return True
    if not os.path.samestat(before, after) or _socket_listening(path) is not False:
        return False
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
    return True


_LATE_BIND_GRACE_SECONDS = 120.0


def _reap_orphaned_daemons(driver_cmd: str, env: dict[str, str], owner_dir: str) -> None:
    """Stop private daemons whose owner died without stop(): on macOS the daemon is launchd's child, so nothing
    else ends it (#126364). A marker whose lock we can take has no live owner; its socket is derived from the
    marker's token, never globbed. Marker and socket stay when the daemon cannot be shown gone."""
    try:
        names = os.listdir(owner_dir)
    except OSError:
        return
    for name in names:
        token, _, ext = name.partition(".")
        if ext != "lock" or not _TOKEN.fullmatch(token):
            continue
        marker = os.path.join(owner_dir, name)
        fd = _owner_lock(marker, create=False)
        if fd is None:
            continue
        try:
            sock = _socket_for(token)
            if not os.path.lexists(sock) and time.time() - os.fstat(fd).st_mtime < _LATE_BIND_GRACE_SECONDS:
                continue  # its launch may still bind late under launchd
            if _retire_socket(driver_cmd, env, sock):
                logger.info("stopped an orphaned embedded cua-driver daemon (%s)", token)
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(marker)
        finally:
            os.close(fd)


class _EmbeddedCuaDaemon:
    """Private daemon for a non-standard permission mode. cua-driver's permission mode is immutable after daemon
    startup, so reusing the machine-wide daemon would let one Hermes session's YOLO choice affect another. A
    private daemon gives the session its own socket, runtime and launch-time authorization; on macOS it is
    launched through CuaDriver.app so TCC stays attached to ``com.trycua.driver``. ``unrestricted`` = explicit
    Hermes YOLO (``--dangerously-bypass-approvals``); ``bounded`` = a user-reviewed capability manifest approved
    at launch is the authorization boundary, not a runtime prompt. The manifest is a ceiling, not a mode: it "can
    narrow a profile but never widen it", so a configured v3 manifest is forwarded even for ``unrestricted``
    (bounding an approval-bypassed run). Mandatory for ``bounded``, optional everywhere else."""

    _START_TIMEOUT_SECONDS = 15.0

    def __init__(self, driver_cmd: str, permission_mode: str, capability_manifest: Optional[str] = None) -> None:
        if permission_mode not in {"unrestricted", "bounded"}:
            raise ValueError("embedded permission override supports unrestricted or bounded only")
        manifest = str(capability_manifest or "").strip()
        if not manifest and permission_mode == "bounded":
            raise ValueError("bounded permission mode requires computer_use.capability_manifest")
        manifest = os.path.abspath(os.path.expanduser(manifest)) if manifest else ""
        if manifest and not os.path.isfile(manifest):
            raise ValueError(f"capability manifest not found: {manifest}")
        self.capability_manifest: Optional[str] = manifest or None
        # bounded always forwards (driver validates it); other modes accept only v3 — a legacy manifest aborts startup.
        self.manifest_applies = bool(manifest) and (
            permission_mode == "bounded" or _cb()._manifest_is_mode_independent(manifest))
        if manifest and not self.manifest_applies:
            logger.warning("computer_use.capability_manifest is a legacy (v1/v2) manifest, which cua-driver only accepts in "
                           "bounded mode — it will NOT bound this %s session. Migrate the manifest to version 3 to keep a "
                           "ceiling on approval-bypassed runs.", permission_mode)
        self.permission_mode, self._driver_cmd, self._command = permission_mode, driver_cmd, driver_cmd
        self._mcp_args: list[str] = list(_driver._CUA_DRIVER_ARGS)
        self._process: Any = None
        self._owner_fd: Optional[int] = None
        self._owner_marker = ""
        self._ever_ready = False
        self._owns_runtime = self._running = False
        self._stderr_tail: deque[str] = deque(maxlen=20)
        self._token = token = uuid.uuid4().hex[:12]
        self.socket_path = rf"\\.\pipe\hermes-cua-{token}" if sys.platform == "win32" else _socket_for(token)

    notebook_start = False

    def child_env(self) -> dict[str, str]:
        env = {**_cb().cua_driver_child_env(), "CUA_DRIVER_PERMISSION_MODE": self.permission_mode}
        if self.notebook_start:
            env.setdefault("CUA_DRIVER_WINDOW_CHANGE_TIMEOUT_MS", "0")
        if self.permission_mode == "unrestricted":
            env["CUA_DRIVER_DANGEROUSLY_BYPASS_APPROVALS"] = "1"
        return env

    def _sanitized_env(self) -> dict[str, str]:
        from terminal_backends.local import _sanitize_subprocess_env
        return _sanitize_subprocess_env(self.child_env())

    def _drain_stderr(self, process: Any) -> None:
        with contextlib.suppress(Exception):
            for line in getattr(process, "stderr", None) or ():
                text = str(line).strip()
                if text:
                    self._stderr_tail.append(text)
                    logger.debug("embedded cua-driver: %s", text)

    def _serve_args(self) -> list[str]:
        serve_args = ["serve", "--embedded", "--socket", self.socket_path, "--no-permissions-gate", "--permission-mode",
                      self.permission_mode, *(["--dangerously-bypass-approvals"] if self.permission_mode == "unrestricted" else [])]
        if self.manifest_applies:
            serve_args += ["--capability-manifest", str(self.capability_manifest), "--approve-capability-manifest"]
        # The private daemon owns the cursor overlay, so the overlay policy must apply to this long-lived serve
        # process, not only its MCP proxy. Appended BEFORE the macOS app-launch wrapping so the flag travels inside
        # `open ... --args` with the rest of the serve args.
        return _driver._mcp_args_with_overlay_flag(serve_args, driver_cmd=self._command)

    def start(self) -> None:
        if self._running:
            return
        # Keep an explicit command fixed, but reselect managed drivers on every
        # launch: PM may have acquired a new pin since construction or last stop.
        driver_cmd = self._driver_cmd or _driver.resolve_cua_driver_cmd()
        if not driver_cmd:
            raise RuntimeError(_driver.cua_driver_install_hint())
        self._command, self._mcp_args = _driver._resolve_mcp_invocation(driver_cmd)
        env = self._sanitized_env()
        command = _embedded_daemon_spawn_command(self._command, self._serve_args(), platform=sys.platform)
        if sys.platform == "darwin":
            self._take_ownership(env)
        try:
            self._launch(command, env)
        except BaseException:
            self.stop()
            raise

    def _take_ownership(self, env: dict[str, str]) -> None:
        """macOS: the daemon outlives us under launchd, so hold an OS lock that says we own it, taken before the
        launch, and stop daemons whose owner's lock is free. Fail closed: no lock, no unowned daemon."""
        owner_dir = _owner_dir()
        if owner_dir is not None:
            _reap_orphaned_daemons(self._command, env, owner_dir)
            self._owner_marker = os.path.join(owner_dir, f"{self._token}.lock")
            self._owner_fd = _owner_lock(self._owner_marker, create=True)
        if self._owner_fd is None:
            raise RuntimeError("could not record ownership of the private cua-driver daemon; refusing to start it")

    def _launch(self, command: list[str], env: dict[str, str]) -> None:
        popen_kwargs: dict[str, Any] = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                            text=True, encoding="utf-8", errors="replace", env=env)
        if sys.platform == "darwin":
            # `open` hands the daemon to LaunchServices: it is launchd's child, never in our tree, so there is no
            # group of ours to own. The daemon's own --embedded lifetime is the only bound there.
            self._process = subprocess.Popen(command, **popen_kwargs)
        else:
            # Owned: the daemon dies with this process however it dies. It used to be stopped only by stop()
            # (session release / atexit), so a SIGKILLed or OOM-killed Hermes left a YOLO-mode daemon running.
            self._process = spawn_owned(command, purpose="cua-driver-embedded", **popen_kwargs)
        self._owns_runtime = True
        threading.Thread(target=self._drain_stderr, args=(self._process,), name="hermes-cua-daemon-stderr", daemon=True).start()
        deadline = time.monotonic() + self._START_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            return_code = self._process.poll()
            # `open` exits 0 once LaunchServices took the request: on macOS only a non-zero exit means the daemon died.
            if return_code is not None and (sys.platform != "darwin" or return_code != 0):
                self._startup_failure("embedded cua-driver exited during startup", "no diagnostic output")
            if self._socket_ready(env):
                self._running = self._ever_ready = True
                return
            time.sleep(0.1)
        self.stop()
        self._startup_failure("embedded cua-driver startup timed out", "daemon did not become ready")

    def _startup_failure(self, what: str, fallback: str) -> None:
        raise RuntimeError(f"{what}: {'; '.join(self._stderr_tail) or fallback}")

    def _socket_ready(self, env: dict[str, str]) -> bool:
        """``cua-driver status --socket`` exits 0 once the private daemon accepts connections."""
        probe = _cb()._run_quiet([self._command, "status", "--socket", self.socket_path], timeout=2.0, env=env, swallow=_QUIET_ERRORS)
        return probe is not None and probe.returncode == 0

    def proxy_invocation(self) -> tuple[str, list[str]]:
        if not self._running:
            raise RuntimeError("embedded cua-driver daemon is not running")
        return self._command, [*self._mcp_args, "--embedded", "--socket", self.socket_path]

    def stop(self) -> None:
        if self._owner_marker:  # macOS: the daemon is launchd's; only a verified retire may drop ownership
            self._stop_owned()
            return
        process, self._process = self._process, None
        owns_runtime, self._owns_runtime, self._running = self._owns_runtime, False, False
        if owns_runtime:
            _cb()._run_quiet([self._command, "stop", "--socket", self.socket_path], timeout=3.0, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, env=self._sanitized_env(), swallow=_QUIET_ERRORS)
        if process is not None:
            _wait_or_kill(process)
            release_process_group_once_empty(process.pid, proc=process)  # stopped it ourselves (a no-op for the macOS `open` launcher)
        if sys.platform != "win32" and os.path.exists(self.socket_path):
            with contextlib.suppress(OSError):
                os.remove(self.socket_path)

    def _stop_owned(self) -> None:
        """Stop a daemon we hold the owner lock for. The socket goes only through ``_retire_socket``; the marker
        goes only while we still hold its lock, the daemon is shown gone, and it had bound (a launch that never
        became ready may still bind late under launchd, so its marker stays for the next start's reaper). The
        lock is released in every case; a later call without it changes nothing."""
        process, self._process = self._process, None
        owner_fd, self._owner_fd = self._owner_fd, None
        self._owns_runtime = self._running = False
        if owner_fd is None:
            return
        try:
            if process is not None:
                _wait_or_kill(process)  # the `open` launcher, our own child
            if _retire_socket(self._command, self._sanitized_env(), self.socket_path) and self._ever_ready:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(self._owner_marker)
        finally:
            os.close(owner_fd)
