"""Bot Desktop runtime: one headless Xfce desktop per Hermes profile, served over RFB on a private
Unix socket, viewed and driven from Hermes Desktop.

Layout under ``<HERMES_HOME>/bot-desktop/``: ``display`` (allocated X display number), ``rfb.sock``
(Xvnc RFB Unix socket, 0600), ``Xauthority``, ``env`` (DISPLAY/XAUTHORITY/DBUS_SESSION_BUS_ADDRESS
published by the launcher once Xfce's bus exists), ``launcher.pid``, ``launcher.log``, ``xdg/``
(per-profile XDG_CONFIG_HOME so two profiles never share xfconf). Everything is profile-scoped via
``get_hermes_home()`` so N profiles in one gateway get N desktops: one screen per bot on the shared
machine.

The launcher is ``launcher.sh`` next to this module; :func:`desktop_env` is what cua-driver and headed
Chromium spawns merge in so the agent acts on this profile's screen and nowhere else.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import logging
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Callable, Dict, Optional

from agent.deadline import poll_until
from hermes_constants import get_hermes_home
from bots.desktop import lease, placement, resources, screen_registry
from bots.desktop.screen_provider import STATUS_FIELDS


def _noop_reap_in_background(_proc: subprocess.Popen) -> None:
    """Pre-update fallback: detached child stays unreaped until this process exits/restarts."""


# v0.23.6 processes cache hermes_cli._subprocess_compat at boot before reap_in_background existed.
reap_in_background = getattr(
    importlib.import_module("hermes_cli._subprocess_compat"),
    "reap_in_background",
    _noop_reap_in_background,
)

logger = logging.getLogger(__name__)

_LAUNCHER = Path(__file__).with_name("launcher.sh")

# Display numbers below 10 collide with real seats and default Xvfb recipes (:99 is popular too); scan a
# private band and record the choice so restarts reuse it.
_DISPLAY_MIN, _DISPLAY_MAX = 20, 89

# Binaries the launcher execs; the package hint is per distro family.
REQUIRED_BINARIES = ("Xvnc", "xfwm4", "xfce4-panel", "xfdesktop", "xfsettingsd", "dbus-run-session",
                     "xauth", "xdpyinfo", "setxkbmap", "xprop")

# Fedora retired the xorg-x11-utils / xorg-x11-server-utils umbrellas (per-binary packages since F35) and dnf5
# refuses the whole transaction on one unknown name, so each REQUIRED_BINARIES entry must come from a package
# listed here that still resolves; tests/bots/desktop/test_bot_desktop_runtime.py holds the binary-to-package map.
PACKAGES = {
    "apt": ["tigervnc-standalone-server", "xfce4-panel", "xfwm4", "xfdesktop4", "xfce4-settings",
            "xfce4-terminal", "dbus-x11", "x11-xserver-utils", "x11-utils", "x11-xkb-utils", "xauth",
            "fonts-dejavu-core"],
    "dnf": ["tigervnc-x11-server", "xfce4-panel", "xfwm4", "xfdesktop", "xfce4-settings",
            "xfce4-terminal", "dbus-daemon", "xsetroot", "xset", "xdpyinfo", "xprop", "xorg-x11-xauth", "setxkbmap",
            "dejavu-sans-fonts"],
    "pacman": ["tigervnc", "xfce4-panel", "xfwm4", "xfdesktop", "xfce4-settings", "xfce4-terminal", "dbus",
               "xorg-xsetroot", "xorg-xset", "xorg-xdpyinfo", "xorg-xprop", "xorg-xauth", "xorg-setxkbmap",
               "ttf-dejavu"],
}


def state_dir() -> Path:
    return get_hermes_home() / "bot-desktop"


def is_supported_host() -> bool:
    return sys.platform.startswith("linux")


def missing_binaries() -> list[str]:
    return [b for b in REQUIRED_BINARIES if shutil.which(b) is None]


def package_manager() -> Optional[str]:
    for pm in ("apt-get", "dnf", "pacman"):
        if shutil.which(pm):
            return "apt" if pm == "apt-get" else pm
    return None


def install_command() -> Optional[str]:
    """The distro command that installs the Bot Desktop packages, as the human would type it on THIS host:
    prefixed with ``sudo`` unless Hermes already runs as root, so it is both what the pane shows and what
    :mod:`bots.desktop.install` runs. ``None`` when no package manager is present.

    Not a promise that it can run here: see :func:`installable`. The published Docker image supervises
    every service under ``s6-setuidgid hermes`` (UID 10000 by default) and ships no ``sudo`` binary, so an
    install on a hosted instance is impossible no matter what this returns."""
    pm = package_manager()
    if pm is None:
        return None
    pkgs = " ".join(PACKAGES[pm])
    body = {
        "apt": f"apt-get install -y --no-install-recommends {pkgs}",
        "dnf": f"dnf install -y {pkgs}",
        "pacman": f"pacman -S --needed --noconfirm {pkgs}",
    }[pm]
    return body if is_root() else f"sudo {body}"


def is_root() -> bool:
    return hasattr(os, "geteuid") and os.geteuid() == 0


def installable() -> bool:
    """Whether :func:`install_command` could actually succeed on this host.

    False on an unprivileged process with no ``sudo`` to reach for, which is exactly the published Docker
    image: services drop to the ``hermes`` user and no ``sudo`` binary is installed. The packages can only
    arrive in the image there, so :func:`start` says that instead of printing a sudo line the user has no
    way to run. ``status()`` still reports ``install_command`` for the pane; surfacing this there needs a
    wire-contract change and is deliberately out of scope.
    """
    if package_manager() is None:
        return False
    return is_root() or shutil.which("sudo") is not None


@dataclass
class DesktopStatus:
    profile: str
    supported: bool
    installed: bool
    missing: list[str]
    running: bool
    pid: Optional[int]
    display: Optional[str]
    socket: Optional[str]
    geometry: str
    install_command: Optional[str]
    browser: Optional[str]  # headed Chromium the dock's Browser icon and the agent's browser share; None = no headed browser
    blocker: Optional[str] = None  # why start() would refuse right now (memory); None = may start
    memory_available_mb: Optional[int] = None
    memory_limit_mb: Optional[int] = None
    placement: str = "gateway"  # "gateway" | "terminal:<backend>" — where Xvnc runs
    image_switch: Optional[dict[str, object]] = None  # pending default-image switch the pane can approve

    def as_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


def _read(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8-sig").strip() or None
    except OSError:
        return None


def _pid_alive(pid: int) -> bool:
    """A zombie is dead for our purposes: a SIGKILLed launcher stays a zombie in the gateway until the next
    Popen reaps it, and reporting it as running would hide its orphaned X server behind a live status."""
    import psutil
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def _create_time(pid: int) -> Optional[float]:
    import psutil
    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error, OverflowError, ValueError):
        return None


def _launcher_identity() -> Optional[tuple[int, float]]:
    """``(pid, create_time)`` of the live launcher, or None. ``launcher.pid`` holds ``"<pid> <create_time>"``:
    a recycled pid with a different start time is somebody else's process and must never be reported as
    ours nor killed by :func:`stop`. The pre-identity single-number format is treated as not running."""
    raw = _read(state_dir() / "launcher.pid")
    pid_s, _, born_s = (raw or "").partition(" ")
    if not pid_s.isdigit() or not born_s:
        return None
    try:
        pid, born = int(pid_s), float(born_s)
    except ValueError:
        return None
    actual = _create_time(pid)
    return (pid, born) if actual is not None and abs(actual - born) < 0.01 and _pid_alive(pid) else None


def _launcher_pid() -> Optional[int]:
    """The live launcher's pid, or None (see :func:`_launcher_identity`)."""
    identity = _launcher_identity()
    return identity[0] if identity is not None else None


def _recorded_launcher_pid() -> Optional[int]:
    """The pid ``launcher.pid`` names, alive or not (the orphan sweep matches process groups against it)."""
    pid_s, _, born_s = (_read(state_dir() / "launcher.pid") or "").partition(" ")
    return int(pid_s) if pid_s.isdigit() and born_s else None


_X_LOCK_DIR = Path("/tmp")  # no-tmp: ok — X servers write .X<n>-lock here by protocol (tests point it at a scratch dir)
_X_UNIX_TABLE = Path("/proc/net/unix")  # the kernel's list of bound Unix sockets (tests point it at a fixture)


def _x_lock_pid(num: int) -> Optional[int]:
    try:
        return int((_X_LOCK_DIR / f".X{num}-lock").read_text(encoding="utf-8-sig").strip())
    except (OSError, ValueError):
        return None


def _x_socket_bound(num: int) -> bool:
    """A running X server keeps ``@/tmp/.X11-unix/X<n>`` (abstract namespace) bound for its whole life; the
    kernel drops it only when the process exits. A /tmp reaper can remove the lock file under a live Xvnc,
    and only this binding then still says the number is taken (a new server on it dies 'already running')."""
    try:
        lines = _X_UNIX_TABLE.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return False
    # no-tmp: ok — detects the X server's display socket at the path the X11 protocol fixes
    return any(line.split()[-1].lstrip("@") == f"/tmp/.X11-unix/X{num}" for line in lines if line.strip())


def _display_in_use(num: int) -> bool:
    """A live X server owns ``:num``: its lock file names a running pid, or its X11 socket is bound. A lock
    left by a crashed server (dead pid, no socket) does not count, so the number can be reclaimed."""
    pid = _x_lock_pid(num)
    return (pid is not None and _pid_alive(pid)) or _x_socket_bound(num)


def _reap_orphaned_server(sd: Path) -> bool:
    """Caller holds ``start.lock`` and has established that no live launcher exists. The launcher runs Xvnc in
    its own session, so a SIGKILLed launcher leaves the X server alive, holding the display and ``rfb.sock``;
    ``status()`` keys on the launcher and says stopped, and a naive restart allocates a second server next
    to it and overwrites the socket path both now claim. The X lock of the recorded display names that
    server: it is ours when it sits in the dead launcher's process group or its command line binds OUR
    socket. When a /tmp reaper took the lock too (or the failed launch dropped ``display``), the socket path
    on the Xvnc command line is the remaining handle — without it one X server leaks per occurrence. Kill it
    (group first), drop the state it left, and report whether anything was signalled."""
    import psutil

    def _binds_our_socket(cmdline: list) -> bool:
        return "Xvnc" in Path(cmdline[0] if cmdline else "").name and str(sd / "rfb.sock") in cmdline

    recorded = _read(sd / "display")
    pid = _x_lock_pid(int(recorded)) if recorded and recorded.isdigit() else None
    if pid is None or not _pid_alive(pid):
        pid = next((p.pid for p in psutil.process_iter(["cmdline"]) if _binds_our_socket(p.info["cmdline"] or [])), None)
        if pid is None:
            return False
    launcher = _recorded_launcher_pid()
    try:
        pgid = os.getpgid(pid)  # windows-footgun: ok — Linux-only runtime (is_supported_host gates start/stop)
        cmdline = psutil.Process(pid).cmdline()
    except (ProcessLookupError, psutil.Error):
        return False
    if pgid != launcher and not _binds_our_socket(cmdline):
        return False  # somebody else's server took the number after we died; never touch it
    logger.warning("Bot Desktop launcher %s is gone but its X server (pid %s) survived on :%s; reaping",
                   launcher, pid, recorded or "?")
    _kill_group_then_wait(pgid if pgid == launcher else None, pid)
    if recorded:
        (_X_LOCK_DIR / f".X{recorded}-lock").unlink(missing_ok=True)
    for name in ("launcher.pid", "env", "rfb.sock"):
        (sd / name).unlink(missing_ok=True)
    return True


def _kill_group_then_wait(pgid: Optional[int], pid: int, grace: float = 2.0) -> None:
    """SIGTERM the group (or the lone pid), SIGKILL whatever is still there after ``grace``."""
    def _signal(sig: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            if pgid is not None:
                os.killpg(pgid, sig)  # windows-footgun: ok — Linux-only runtime (is_supported_host gates start/stop)
            else:
                os.kill(pid, sig)
    def _anything_left() -> bool:
        # The leader dying first is the common case (bash exits on TERM, Xvnc traps it); the group is
        # done only when killpg(0) finds nobody, else a TERM-ignoring descendant keeps the display.
        if pgid is None:
            return _pid_alive(pid)
        try:
            os.killpg(pgid, 0)  # windows-footgun: ok — Linux-only runtime (is_supported_host gates start/stop)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _reap_if_ours() -> None:
        # The launcher was Popen'd by whichever gateway started it; a later gateway that stops it holds
        # no Popen, so the dead leader would sit as a zombie in our table (and count as "left").
        with contextlib.suppress(ChildProcessError, OSError):
            os.waitpid(pid, os.WNOHANG)  # windows-footgun: ok — Linux-only runtime (is_supported_host gates start/stop)

    def _gone() -> bool:
        _reap_if_ours()
        return not _anything_left()

    _signal(signal.SIGTERM)
    if poll_until(_gone, grace, 0.05):
        return
    _signal(signal.SIGKILL)  # windows-footgun: ok — Linux-only runtime (is_supported_host gates start/stop)
    time.sleep(0.1)
    _reap_if_ours()


# Host-wide (every profile allocates from one band), so it lives outside any profile home. A predictable
# name must not be squattable: XDG_RUNTIME_DIR is the boundary — 0700 from logind, or from
# docker/stage2-hook.sh in containers, which have none.
_ALLOC_LOCK = Path(os.environ.get("XDG_RUNTIME_DIR") or Path.home() / ".cache") / "hermes-bot-desktop-alloc.lock"


@contextlib.contextmanager
def _flocked(path: Path):
    import fcntl  # windows-footgun: ok — Linux-only runtime (is_supported_host gates start)
    with open(path, "a+", encoding="utf-8") as fh:  # windows-footgun: ok — Linux-only runtime
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield fh
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _pick_display() -> int:
    """Caller holds ``_ALLOC_LOCK``. The recorded number is only reused when no OTHER server holds it now:
    after profile A stops, B may have taken A's number, and A's launcher must never unlink B's socket."""
    recorded = _read(state_dir() / "display")
    if recorded and recorded.isdigit() and not _display_in_use(int(recorded)):
        return int(recorded)
    for num in range(_DISPLAY_MIN, _DISPLAY_MAX + 1):
        if not _display_in_use(num):
            return num
    raise RuntimeError("no free X display number in the Bot Desktop band")


def desktop_env(base_env: Optional[dict[str, str]] = None) -> dict[str, str]:
    """``base_env`` (default ``os.environ``) with this profile's DISPLAY/XAUTHORITY/DBUS_SESSION_BUS_ADDRESS
    merged in when its desktop is running. Unchanged otherwise, so hosts with a real seat keep it.
    Pure: never starts anything (it is called from env builders, status probes and tests). While the screen is
    hosted inside the terminal backend this machine's seat is removed instead: a GUI child started here then has
    no screen and fails, rather than acting on the seat a human is sitting at (#90374 class)."""
    from bots.desktop import sandbox_host
    env = dict(os.environ if base_env is None else base_env)
    published = host_published_env()
    if published:
        touch_activity()  # a browser / cua-driver spawn is the agent using its screen
        env.update(published)
        env["XDG_SESSION_TYPE"] = "x11"  # the published screen, not the gateway’s login session
        env.pop("WAYLAND_DISPLAY", None)  # X11 desktop; a leaked Wayland socket flips GTK/Chromium backends
    elif sandbox_host._read_marker():
        for key in ("DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS", "WAYLAND_DISPLAY"):
            env.pop(key, None)
        if is_running():
            touch_activity()  # the sandbox-hosted screen: the spawn is still the agent using it
    return env


def host_published_env() -> dict[str, str]:
    """The published values that are valid for a process started on THIS machine: the gateway-hosted screen's,
    or ``{}`` while the host-side marker routes the screen to the terminal backend. Those values name a display,
    an Xauthority file and XDG dirs inside the sandbox; only processes run there (:func:`published_env`) use them."""
    from bots.desktop import sandbox_host
    if sandbox_host._read_marker():
        return {}
    return published_env()


def ensure_started_for_tool() -> None:
    """Tool-boundary hook (``computer_use`` dispatch and the headed Chromium spawn sites of the browser tool).

    Under ``terminal`` placement the sandbox screen is brought up on first use unconditionally: the sandbox is
    the boundary the user chose, a screen inside it touches nothing outside it, and the tools below refuse
    rather than run on the host when it is not up. On the gateway host, ``bot_desktop.auto_start`` (opt-in,
    default off) starts a Linux host's screen when it has NO display and the packages installed, so a headless
    gateway works the first time. Host failure is not an error here (the tool's own "no display" diagnosis is
    the right message then); a sandbox start failure is logged and left for :func:`tool_placement` to raise."""
    if published_env().get("DISPLAY"):
        touch_activity()
        return
    where = placement.resolve()
    if where.where == placement.REFUSED:
        return  # tool_placement() raises the reason at the spawn site
    if where.where == placement.TERMINAL:
        try:
            start(for_tool=True)
        except Exception as exc:
            logger.info("Bot Desktop sandbox start deferred to the tool: %s", exc)
        return
    if not _should_auto_start(os.environ):
        return
    try:
        start()
    except Exception as exc:
        logger.info("Bot Desktop auto-start skipped: %s", exc)


def tool_placement() -> str:
    """Where the browser / cua-driver a tool is about to spawn MUST run: ``placement.GATEWAY`` or
    ``placement.TERMINAL``. Policy first, liveness second: a ``terminal`` placement whose screen is down gets
    it started here (raising with the blocker when it cannot come up) and a ``refused`` placement raises its
    reason. Neither ever yields the host — a screen that happens to be down is not permission to run the
    agent's browser outside the sandbox the user chose."""
    where = placement.resolve()
    if where.where == placement.REFUSED:
        raise RuntimeError(where.reason)
    if where.where == placement.GATEWAY:
        return placement.GATEWAY
    if not sandbox_screen_running() or not published_env().get("DISPLAY"):
        start(for_tool=True)
    return placement.TERMINAL


def _should_auto_start(env: dict[str, str]) -> bool:
    if not is_supported_host() or env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"):
        return False
    if missing_binaries():
        return False
    from hermes_cli.config import load_config_readonly
    cfg = load_config_readonly().get("bot_desktop") or {}
    return bool(cfg.get("auto_start", False))


# ---- idle auto-stop -------------------------------------------------------------------------------
# A desktop nobody is using still holds ~220 MiB (plus whatever browser was left open). Every use —
# a computer_use action, a browser spawn onto the screen, a viewer attached, a human takeover — stamps
# ``activity``; :func:`stop_if_idle` stops a screen idle past ``bot_desktop.idle_stop_minutes`` unless a
# human is using it (see the lease lapse below). Two callers apply it: the gateway's display watcher and
# the screen's own launcher (``idle_watch``), so a screen whose gateway never came back still stops. The
# next use starts it again.
DEFAULT_IDLE_STOP_MINUTES = 30
# A human holding the screen is never timed out while there is evidence of one: an attached viewer stamps
# ``activity`` (every RFB update it receives, at most once a minute; the panel clock repaints every minute).
# A human lease with no stamp for this many windows, and never less than HUMAN_LEASE_ABANDONED_MIN_S, is
# a link that dropped and never came back, or a corrupt lease file (which reads as human): the screen is
# stopped like any idle one. The floor keeps a short window (idle_stop_minutes: 0.1) from timing out a
# human between two viewer stamps, which can be up to about two minutes apart.
HUMAN_LEASE_ABANDONED_WINDOWS = 4
HUMAN_LEASE_ABANDONED_MIN_S = 600.0


def touch_activity() -> None:
    path = state_dir() / "activity"
    try:
        path.touch()
        os.utime(path, None)
    except OSError:
        pass


def idle_seconds() -> Optional[float]:
    """Seconds since the last stamped use; None when the screen never recorded one (falls back to the
    env file's publish time so a screen started and then forgotten still ages)."""
    for name in ("activity", "env"):
        try:
            return max(0.0, time.time() - (state_dir() / name).stat().st_mtime)
        except OSError:
            continue
    return None


def idle_stop_seconds() -> float:
    from hermes_cli.config import load_config_readonly
    cfg = load_config_readonly().get("bot_desktop") or {}
    try:
        minutes = float(cfg.get("idle_stop_minutes", DEFAULT_IDLE_STOP_MINUTES))
    except (TypeError, ValueError):
        minutes = DEFAULT_IDLE_STOP_MINUTES
    # .inf ("never") is off, like 0, and so are .nan and a window too large to convert to seconds (1e308): none
    # can ever be due, and the launcher's next-check arithmetic would raise on them and fail start().
    seconds = minutes * 60
    return seconds if math.isfinite(seconds) and seconds > 0 else 0.0


def _idle_due(launcher: Optional[tuple[int, float]]) -> Optional[float]:
    """Idle seconds when the screen is due for the idle stop now, else None. ``launcher`` (``(pid,
    create_time)``) limits it to that one screen: a replacement started since is never due."""
    limit = idle_stop_seconds()
    if limit <= 0 or not is_running():
        return None
    if launcher is not None:
        current = _launcher_identity()
        if current is None or current[0] != launcher[0] or abs(current[1] - launcher[1]) >= 0.01:
            return None
    idle = idle_seconds()
    if idle is None or idle < limit:
        return None
    abandoned_after = max(limit * HUMAN_LEASE_ABANDONED_WINDOWS, HUMAN_LEASE_ABANDONED_MIN_S)
    # A bound profile's lease belongs to the provider's screen: it does not keep core's leftover one running.
    if not _provider_bound() and lease.get().holder == lease.HUMAN and idle < abandoned_after:
        return None
    return idle


def _provider_bound() -> bool:
    """Whether the profile is bound to a provider's screen (private or shared), or its binding cannot be
    read. Core's idle time and launcher describe only core's own screen, never that one."""
    try:
        return lease.binding() is not None
    except RuntimeError:
        return True


def stop_if_idle(launcher: Optional[tuple[int, float]] = None) -> bool:
    """Stop this profile's screen when it has been idle past the limit and no human holds it (a human lease
    with no use for ``HUMAN_LEASE_ABANDONED_WINDOWS`` windows, and at least ``HUMAN_LEASE_ABANDONED_MIN_S``,
    counts as abandoned). True when it was stopped. ``launcher`` names the screen the caller judges (the
    launcher's own check passes it). Stopping a screen for an abandoned human lease also hands that lease back
    to the agent, unless the profile is bound to a provider: its lease belongs to the provider's screen, so it
    is never released here (and never keeps core's own leftover screen running).

    The decision is taken again under ``start.lock`` before anything is killed: a check that waited on the
    lock while the screen was stopped and started again (or used) must not kill the screen it finds then."""
    idle = _idle_due(launcher)
    if idle is None:
        return False
    held: Optional[lease.Lease] = None  # the lease the final decision saw

    def still_due() -> bool:
        nonlocal held
        # Read before _idle_due reads it: a takeover landing between the two reads then carries a newer
        # epoch than the one released below, so it is kept instead of being handed back.
        held = None if _provider_bound() else lease.get()
        return _idle_due(launcher) is not None

    logger.info("Bot Desktop for profile %s idle for %.0f min; stopping", _profile_name(), idle / 60)
    if not stop(still_due=still_due):
        return False
    if held is not None and held.holder == lease.HUMAN:
        # An abandoned human lease stopped the screen. Left in place it would fence the agent out of the next
        # screen ("a human has control"); only the lease generation judged abandoned goes, so any takeover
        # since (another viewer, or the same one handing back and taking over again) is kept.
        try:
            lease.release(held.viewer_id, epoch=held.epoch)
        except OSError as exc:  # the screen is already stopped: a full or read-only home must not undo that
            logger.warning("Bot Desktop for profile %s stopped, but its abandoned lease was not released: %s",
                           _profile_name(), exc)
    return True


def published_env() -> dict[str, str]:
    """Variables the launcher wrote once Xfce's private bus existed; empty when the desktop is down.

    Pure file reads on the common path: this is called from every browser / cua-driver env builder, so it
    must not load config (that initializes HERMES_HOME). A sandbox-hosted screen leaves a host-side marker at
    start; only its presence routes to the sandbox probe."""
    from bots.desktop import sandbox_host
    if sandbox_host._read_marker():
        return _sandbox_published_env()
    if _launcher_pid() is None:
        return {}
    raw = _read(state_dir() / "env")
    if not raw:
        return {}
    out: dict[str, str] = {}
    for line in raw.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            out[key.strip()] = value.strip()
    return out


def rfb_socket_path() -> Optional[Path]:
    """Host path of the RFB socket; None when down OR when the screen lives in a sandbox (use
    :func:`open_rfb_stream` there: the socket is not on this filesystem)."""
    from bots.desktop import sandbox_host
    if sandbox_host._read_marker():
        return None
    sock = state_dir() / "rfb.sock"
    return sock if _launcher_pid() is not None and sock.exists() else None


def in_sandbox() -> bool:
    """True when this profile's screen is placed inside the terminal backend (policy; reads config)."""
    return placement.resolve().where == placement.TERMINAL


def sandbox_screen_running() -> bool:
    """True when a sandbox-hosted screen is UP for this profile: the start marker exists AND the sandbox it
    names is alive — registered in this process, or (after a gateway restart emptied the registry) the
    marker's recorded container still running. Only a sandbox that is provably gone (its container removed
    out from under us) drops the marker, so the next start rebuilds instead of the browser exec-ing into a
    dead container; an unregistered-but-alive one is re-attached by ``_sandbox_env(create=True)`` at the
    next spawn (the terminal planner reuses the persisted container by label)."""
    from bots.desktop import sandbox_host
    marker = sandbox_host._read_marker()
    if not marker:
        return False
    if _sandbox_env(create=False) is not None:
        return True
    if sandbox_host.marker_sandbox_alive(marker):
        return True
    sandbox_host._marker().unlink(missing_ok=True)
    return False


def _owned_sandbox_env():
    """The environment hosting the screen the marker records, re-attaching after a restart when the recorded
    sandbox is still alive; None when there is no marker or its sandbox is gone. Never builds a sandbox for
    a screen that is not there."""
    from bots.desktop import sandbox_host
    marker = sandbox_host._read_marker()
    if not marker:
        return None
    env = _sandbox_env(create=False)
    if env is not None:
        return env
    if sandbox_host.marker_sandbox_alive(marker):
        return _sandbox_env(create=True)
    return None


def is_running() -> bool:
    return bool(published_env().get("DISPLAY"))


def screen_available() -> bool:
    """True when this profile has a screen that a viewer can be attached to: a plugin provider serving it,
    the host RFB socket, or a sandbox-hosted screen. ``display.observe``'s precondition."""
    try:
        screen = screen_provider()
    except ScreenUnavailable:
        return False
    if screen is not None:
        try:
            return bool(screen[0].status(screen[1]).get("running"))
        except Exception as exc:
            logger.warning("Bot Screen provider '%s' failed status(): %s", screen[0].name, exc, exc_info=True)
            return False
    return rfb_socket_path() is not None or sandbox_screen_running()


def screen_instance() -> Optional[str]:
    """Names the running screen for the control lease (:mod:`bots.desktop.screen_lock`), or the sandbox it is in.
    None when no screen is up or that cannot be told; a takeover never waits on or fails for this."""
    if _provider_bound():
        return lease.PROVIDER_SCREEN  # the person is on the provider's screen, whatever core runs beside it
    # health: allow PLC0415 -- lazy like every use in this module: a host-only screen never loads the terminal backends
    from bots.desktop import sandbox_host
    try:
        if marker := sandbox_host._read_marker():
            return sandbox_host.screen_name(marker)  # without asking the sandbox, which can take seconds
        if not is_running():
            return None
        # health: allow PLC0415 -- Linux only (fcntl)
        from bots.desktop import screen_lock
        identity = _launcher_identity()
        return screen_lock.name(identity) if identity else None
    except Exception:
        logger.warning("Bot Desktop: could not tell which screen a takeover is on", exc_info=True)
        return None


def _hand_new_screen_to_agent(gone: Optional[str], booted: Optional[float] = None) -> None:
    try:
        lease.screen_replaced(gone, booted=booted)
    except OSError as exc:  # a full or read-only home: the old lease stays, and the person can still hand back
        logger.warning("Bot Desktop for profile %s: the previous screen's lease was not renewed: %s",
                       _profile_name(), exc)


def open_rfb_stream() -> subprocess.Popen:
    """Popen whose stdin/stdout carry RFB bytes for a sandbox-hosted screen (``in_sandbox()`` only). Reaches
    the sandbox the way status and the thumbnail do (:func:`_owned_sandbox_env`), so a viewer served by a
    process that did not start the screen (a restarted gateway) re-attaches instead of going black."""
    from bots.desktop import sandbox_host
    env = _owned_sandbox_env()
    if env is None:
        raise RuntimeError("the sandbox hosting this screen is not running")
    return sandbox_host.open_rfb_stream(env, _profile_name())


def geometry() -> str:
    from hermes_cli.config import load_config_readonly
    cfg = load_config_readonly().get("bot_desktop") or {}
    return str(cfg.get("geometry") or "1440x900")


def status(profile: Optional[str] = None) -> DesktopStatus:
    try:
        screen = screen_provider()
    except ScreenUnavailable as exc:
        return _unavailable(profile, exc)
    if screen is not None:
        # A plugin serves this profile: its answer is the whole status, never merged with the host's.
        return _from_provider(screen, profile)
    core = _core_status(profile)
    blocker = _unknown_binding_blocker()
    return core if blocker is None else dataclasses.replace(core, blocker=blocker)


def _unknown_binding_blocker() -> Optional[str]:
    """Why agents are refused when the file saying which screen this profile is on cannot be read, naming
    it so a person can fix or remove it. Core never deletes it by itself."""
    try:
        lease.binding()
    except RuntimeError as exc:
        return _binding_blocker(exc)
    return None


def _core_status(profile: Optional[str]) -> DesktopStatus:
    from browser import desktop_profile as _bd_browser  # health: allow PLC0415 -- browser.desktop_profile imports this module at its top, so a top-level import here is a cycle
    from bots.desktop import sandbox_host  # health: allow PLC0415 -- moved verbatim from status(); sandbox_host pulls terminal_backends (~600 ms import), which every other use here defers too
    where = placement.resolve()
    if where.where == placement.TERMINAL or sandbox_host._read_marker():
        # A screen already running inside a sandbox is reported (and stoppable) even after the placement
        # setting moved: the recorded owner wins over the current policy until it is stopped.
        return _sandbox_status(profile, where)
    missing: list[str] = missing_binaries() if is_supported_host() else list(REQUIRED_BINARIES)
    pid = _launcher_pid()
    env = published_env()
    running = pid is not None and bool(env.get("DISPLAY"))
    mem = resources.memory_info() if is_supported_host() else resources.MemoryInfo(None, None)
    return DesktopStatus(
        profile=profile or _profile_name(),
        supported=is_supported_host(),
        installed=not missing,
        missing=missing,
        running=running,
        pid=pid,
        display=env.get("DISPLAY"),
        socket=str(rfb_socket_path()) if rfb_socket_path() else None,
        geometry=geometry(),
        install_command=install_command() if missing else None,
        browser=_bd_browser.executable() if is_supported_host() else None,
        # A running screen is never "blocked": the check guards the allocation, not the session.
        blocker=None if running or missing or not is_supported_host() else resources.memory_blocker(mem),
        memory_available_mb=mem.available_mb,
        memory_limit_mb=mem.limit_mb,
    )


def _sandbox_status(profile: Optional[str], where) -> DesktopStatus:
    """Status of a sandbox-placed screen. Package presence is only known once the sandbox exists; before
    that the pane shows "installed" with the image hint carried in ``install_command`` so Start can explain."""
    from bots.desktop import sandbox_host
    env = _owned_sandbox_env() or _sandbox_env(create=False)
    missing = sandbox_host.missing_binaries(env) if env is not None else []
    published = sandbox_host.published_env(env, profile or _profile_name()) if env is not None else {}
    running = bool(published.get("DISPLAY"))
    # No install_command: the pane's Install button runs apt on the HOST, which is the wrong machine here.
    # A sandbox missing the stack is a blocker (shown in place of Start) naming the image that has it.
    blocker = None
    image_switch = None
    if missing:
        advice = sandbox_host.plugin_image_advice(where.backend) or (
            f"use {sandbox_host.SANDBOX_IMAGE_HINT} as terminal.{where.backend}_image (the default sandbox base "
            f"plus the desktop stack)")
        blocker = (f"The terminal backend's sandbox image lacks {', '.join(missing)}. {advice[0].upper()}{advice[1:]}, "
                   f"or set bot_desktop.placement: gateway.")
        if where.backend == "docker":
            # The usual reason on an upgraded install: the persisted container predates the default
            # flip and was kept on purpose. The pane offers the switch instead of a config hint.
            from hermes_cli.sandbox_image_switch import pending
            sw = pending()
            if sw is not None:
                image_switch = {"current_image": sw.current_image, "target_image": sw.target_image,
                                "containers": len(sw.containers)}
                blocker = (f"Your sandbox container still runs {sw.current_image}, which has no desktop. "
                           f"Switch it to {sw.target_image}: files in /root and /workspace stay, packages "
                           f"installed inside the container are reinstalled on demand.")
    return DesktopStatus(
        profile=profile or _profile_name(),
        supported=True,
        installed=True,
        missing=missing,
        running=running,
        pid=None,
        display=published.get("DISPLAY"),
        socket=None,
        geometry=geometry(),
        install_command=None,
        browser=None,
        blocker=blocker,
        memory_available_mb=None,
        memory_limit_mb=None,
        placement=f"{placement.TERMINAL}:{where.backend}",
        image_switch=image_switch,
    )


def _profile_name() -> str:
    try:
        from hermes_cli.profiles import get_active_profile_name
        return get_active_profile_name() or "default"
    except Exception:
        return "default"


# ── plugin screen providers ───────────────────────────────────────────────────────────────────────
# A plugin may serve this profile's screen itself (``PluginContext.register_screen_provider``). Core
# then keeps auth, tickets and the lease and asks the provider for state, start/stop, a thumbnail and
# an RFB stream only (``bots.desktop.screen_provider``). No provider registered (the common case)
# means every helper below returns before touching anything, so the Linux path is unchanged.


class ScreenUnavailable(RuntimeError):
    """The profile's screen belongs to a provider that cannot answer for it right now. Never a reason to
    show or drive core's own screen instead."""


def _label(provider) -> str:
    return screen_registry._label(provider)


def screen_provider():
    """``(provider, profile_key)`` serving the ACTIVE profile, or ``None``. Binds the profile to the screen
    the provider names (``screen_id``) before returning it, so every profile on that screen shares one
    takeover. Raises :class:`ScreenUnavailable` when the provider that serves or owns the profile fails.

    ``profile_key`` is the profile home the answer was judged for, handed back to the provider verbatim.
    With nothing registered this is a registry lookup: it reads and writes no file.
    """
    try:
        if not screen_registry.list_providers():  # ty: ignore[missing-attribute]  # bound by _registry.export(globals())
            return None
    except Exception as exc:
        # Not the same as "nothing registered": a profile bound to a provider's screen has an owner.
        if _provider_bound():
            raise ScreenUnavailable(f"The plugin that serves this profile's screen could not be looked up: {exc}") from exc
        logger.warning("Bot Screen provider lookup failed; using core behaviour", exc_info=True)
        return None
    try:
        bound = lease.binding()
    except RuntimeError:
        bound = None  # unknown: a serving provider rewrites it below, otherwise status() names the file
    try:
        provider = screen_registry.active(owner=bound.provider if bound else None)
    except screen_registry.OwnerFailed as exc:
        raise ScreenUnavailable(str(exc)) from exc
    if provider is None:
        # The owner answering False hands the screen back; one that is not registered here keeps it.
        if bound is not None and screen_registry.get_provider(bound.provider) is not None:  # ty: ignore[missing-attribute]  # bound by _registry.export(globals())
            try:
                lease.unbind_screen()
            except (RuntimeError, OSError) as exc:
                raise ScreenUnavailable(f"{bound.provider} no longer serves this profile, but its screen "
                                        f"cannot be released: {exc}") from exc
        return None
    profile_key = str(get_hermes_home())
    try:
        sid = provider.screen_id(profile_key)
    except Exception as exc:
        raise ScreenUnavailable(f"{_label(provider)} could not name this profile's screen: {exc}") from exc
    if sid is not None and (not isinstance(sid, str) or not sid):
        raise ScreenUnavailable(f"{_label(provider)} returned the invalid screen_id {sid!r}; it must be a "
                                f"non-empty string or None")
    try:
        lease.bind_screen(provider.name, None if sid is None else
                          lease.HOST_SCREEN if sid == lease.HOST_SCREEN else f"{provider.name}:{sid}")
    except (RuntimeError, OSError) as exc:
        raise ScreenUnavailable(f"{_label(provider)} cannot move this profile to its screen: {exc}") from exc
    return provider, profile_key


def _unavailable(profile: Optional[str], reason: object) -> DesktopStatus:
    """What the pane shows for a profile whose provider cannot answer: not running, with the reason."""
    return DesktopStatus(
        profile=profile or _profile_name(), supported=False, installed=False, missing=[],
        running=False, pid=None, display=None, socket=None, geometry=geometry(),
        install_command=None, browser=None, blocker=str(reason),
    )


def _from_provider(screen, profile: Optional[str]) -> DesktopStatus:
    """A provider's status mapping as a :class:`DesktopStatus`, merged over core's defaults."""
    provider, profile_key = screen
    try:
        raw = provider.status(profile_key)
        values = {k: v for k, v in dict(raw or {}).items() if k in STATUS_FIELDS}
        running = bool(values.pop("running", False))
        if "socket" not in values:
            sock = provider.socket_path() if running else None
            values["socket"] = str(sock) if sock is not None else None
        fields: dict[str, Any] = {
            "profile": profile or values.pop("profile", None) or _profile_name(),
            "supported": True, "installed": True, "missing": [], "pid": None, "display": None,
            "geometry": geometry(), "install_command": None, "browser": None, "blocker": None,
            "memory_available_mb": None, "memory_limit_mb": None, "placement": "gateway",
        }
        fields.update(values)
        fields["running"] = running
        return DesktopStatus(**fields)
    except Exception as exc:
        logger.warning("Bot Screen provider '%s' failed status(): %s", getattr(provider, "name", "?"), exc,
                       exc_info=True)
        return _unavailable(profile, f"{_label(provider)} is unavailable: {exc}")


def _provider_call(screen, what: str, call: Callable[[], Any]) -> Any:
    """Run a provider's start or stop. Its own ``RuntimeError`` explains a refusal and travels as core's
    would; any other failure is an error for this profile, never a reason to run core's screen."""
    try:
        return call()
    except RuntimeError:
        raise
    except Exception as exc:
        logger.warning("Bot Screen provider '%s' failed %s(): %s", screen[0].name, what, exc)
        raise ScreenUnavailable(f"{_label(screen[0])} failed to {what}: {exc}") from exc


def _provider_start(screen, wait_seconds: float) -> DesktopStatus:
    _provider_call(screen, "start", lambda: screen[0].start(wait_seconds=wait_seconds))
    return _from_provider(screen, None)


def _provider_stop(screen) -> bool:
    return bool(_provider_call(screen, "stop", screen[0].stop))


def _leave_unregistered_owner() -> None:
    """Core is about to start its own screen, so a binding left by a provider that is not registered here
    ends first. Refused (nothing started) while the screen is human-held, or when the binding is unreadable."""
    try:
        try:
            bound = lease.binding()
        except RuntimeError as exc:
            raise RuntimeError(_binding_blocker(exc)) from exc
        if bound is not None:
            lease.unbind_screen()
    except (RuntimeError, OSError) as exc:
        raise RuntimeError(f"Core cannot start its own screen for this profile: {exc}") from exc


def drives_host_screen() -> bool:
    """Whether this profile's agent works on the host machine's own desktop: its placement is not the
    terminal sandbox and no screen is published for it. Starts nothing; an error counts as True, so a
    takeover of the host screen is still honoured."""
    try:
        return placement.resolve().where != placement.TERMINAL and not published_env().get("DISPLAY")
    except Exception:
        logger.warning("Bot Desktop could not tell whether the agent drives the host screen", exc_info=True)
        return True


def agent_admission():
    """Bind this profile to its screen, then admit the agent or raise ``HumanHasControl``. A profile whose
    Screen pane was never opened is otherwise unbound and would be admitted on a screen another profile's
    human holds. A provider that cannot answer refuses with its own reason; a human's hold wins the
    message. With nothing registered this costs the registry lookup and the lease reads."""
    try:
        screen_provider()
        unavailable = None
    except ScreenUnavailable as exc:
        unavailable = exc
    try:
        admission = lease.agent_admission(drives_host=drives_host_screen())
    except lease.HumanHasControl as refused:
        try:
            lease.binding()
        except RuntimeError as exc:  # not a takeover: the screen.json that says which screen is unreadable
            raise lease.HumanHasControl(_binding_blocker(exc)) from exc
        raise refused
    if unavailable is not None:
        raise lease.HumanHasControl(str(unavailable)) from unavailable
    return admission


def admission_moved(admitted: tuple) -> bool:
    """Whether any record of the whole admission (this profile's, its shared screen's, the host's) changed
    since ``admitted``, so a takeover through another profile on the screen, even one already handed back,
    voids the result. A record that no longer applies is ignored (starting a screen ends the host's). A
    provider that failed meanwhile raises ``HumanHasControl`` with its own reason."""
    try:
        now = dict(agent_admission().epoch)
    except lease.HumanHasControl as e:
        if str(e) != lease.HUMAN_CONTROL_MESSAGE:
            raise
        return True
    return any(now.get(label, epoch) != epoch for label, epoch in admitted) or not now.keys() <= dict(admitted).keys()


def admission_files():
    """``lease.record_files`` for the records ``agent_admission`` checks. Binds the profile first, as that does:
    a binding made only later, by the admission itself, would look like a move to another screen."""
    try:
        screen_provider()
    except ScreenUnavailable:
        pass  # the admission refuses with the provider's reason
    return lease.record_files(host=drives_host_screen())


def _binding_blocker(exc: Exception) -> str:
    return (f"{exc}: core cannot tell which screen this profile is on. Fix or remove "
            f"{lease._binding_path(None)}")


# The gate lives in ``resources`` so start() and status() cannot disagree about it. Measured in the
# official image: gateway idle 304 MiB, +216 for Xvnc/Xfce, 1073 MiB with one Chromium page. The OOM
# killer picks by score, so on a small instance the casualty is the dashboard or the gateway, not the
# desktop that caused the pressure.


def start(*, wait_seconds: float = 15.0, for_tool: bool = False) -> DesktopStatus:
    """Start this profile's desktop (idempotent). Blocks until the launcher publishes its env file or
    ``wait_seconds`` pass; raises ``RuntimeError`` naming the blocker.

    ``bot_desktop.placement`` decides WHERE: inside the configured terminal backend (docker/ssh/a streaming plugin backend;
    ``sandbox_host``), or on the gateway host (the rest of this function). A sandbox backend that cannot host
    a screen refuses rather than silently falling back to the host beside it.

    A provider that serves the profile starts its own screen instead. ``for_tool`` is a browser or cua-driver
    about to run inside the terminal sandbox: it needs the sandbox's own DISPLAY, which no provider publishes,
    so that screen is started beside the provider's. The profile stays bound to the provider's screen, whose
    takeover pauses those tools too.

    Two locks: the per-profile ``start.lock``, held from the running-check to the launcher's publish so two
    start() calls for one profile spawn one launcher (the loser sees it running), and the host-wide
    display-allocation lock, held only until this Xvnc has written ``/tmp/.X<n>-lock`` (a second profile
    picking the same number before that would fail and its stale-lock cleanup could remove our socket).
    Holding it for the whole Xfce bring-up serialized every profile's start behind one desktop launch."""
    screen = screen_provider()
    if screen is not None and not for_tool:
        return _provider_start(screen, wait_seconds)
    where = placement.resolve()
    if screen is not None and where.where != placement.TERMINAL:
        return _provider_start(screen, wait_seconds)
    if where.where == placement.REFUSED:
        raise RuntimeError(where.reason)
    if where.where == placement.TERMINAL:
        return _start_in_sandbox(wait_seconds, keep_binding=screen is not None)
    if not is_supported_host():
        raise RuntimeError("Bot Desktop runs on Linux gateway hosts only")
    missing = missing_binaries()
    if missing:
        # Three dead ends: an operator told "unprivileged, no sudo" while running as root hunts the wrong bug.
        need = f"Bot Desktop needs {', '.join(missing)} on the gateway host"
        if package_manager() is None:
            raise RuntimeError(
                f"{need}, and no supported package manager (apt/dnf/pacman) is available to install them. "
                "Install TigerVNC (Xvnc) and the Xfce core components with this distro's own tooling.")
        if not installable():
            raise RuntimeError(
                f"{need}, and this host cannot install them: the process is unprivileged and there is no "
                "sudo. On the published Docker image the packages have to be baked in, so this needs a "
                "newer image rather than an install.")
        raise RuntimeError(f"{need}. Install: {install_command()}")
    sd = state_dir()
    sd.mkdir(parents=True, exist_ok=True)
    os.chmod(sd, 0o700)
    with _flocked(sd / "start.lock"):
        if _launcher_pid() is not None and published_env().get("DISPLAY"):
            return status()
        from bots.desktop import resources
        floor = resources.min_free_mb()
        mem = resources.memory_info()
        if (blocker := resources.memory_blocker(mem, need=floor)) is not None:
            raise RuntimeError(blocker)
        if mem.available_mb is not None and mem.available_mb < resources.tight_headroom_mb(floor):
            logger.warning(
                "Bot Desktop starting with %d MB available; a browser with a few pages open can use most "
                "of that.", mem.available_mb)
        _leave_unregistered_owner()
        # A server that outlived its launcher may have had its person attached until this start killed it: their
        # lease stays, for them to hand back.
        survived = _reap_orphaned_server(sd) if _launcher_pid() is None else _stop_locked(sd)
        # health: allow PLC0415 -- Linux only (fcntl)
        from bots.desktop import screen_lock
        lock, gone = screen_lock.claim(sd)  # before anything of a screen running elsewhere is replaced
        try:
            if not survived:
                # health: allow PLC0415 -- lazy like every use in this module
                from bots.desktop import sandbox_host
                on_host = not sandbox_host._read_marker()  # else the last screen was in a sandbox
                _hand_new_screen_to_agent(gone, screen_lock.booted_at(sd) if on_host else None)
            _ALLOC_LOCK.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            return _spawn_and_wait(sd, wait_seconds, lock)
        except RuntimeError:
            # _pick_display reuses the recorded number first: left in place after a failed launch (e.g. Xvnc
            # 'server already running' on it), every retry would pick the same number and the profile wedges.
            (sd / "display").unlink(missing_ok=True)
            raise
        finally:
            if lock is not None:
                lock.close()  # the X server has its own copy


def _spawn_and_wait(sd: Path, wait_seconds: float, lock: Optional[IO[str]] = None) -> DesktopStatus:
    """Caller holds ``start.lock``; ``lock`` is ``screen.lock``, for the X server to hold. Takes ``_ALLOC_LOCK``
    itself, from picking the number to Xvnc's claim."""
    with contextlib.ExitStack() as alloc:
        alloc.enter_context(_flocked(_ALLOC_LOCK))
        num = _pick_display()
        (sd / "display").write_text(str(num), encoding="utf-8")
        env_file = sd / "env"
        env_file.unlink(missing_ok=True)

        # The agent drives this desktop and its dock opens a terminal, so it starts from the
        # scrubbed child env like any other agent child, keeping the user's HOME.
        from terminal_backends.local import served_profile_child_env
        child_env = served_profile_child_env(inherit_credentials=False)
        child_env["HOME"] = child_env["HERMES_REAL_HOME"]
        for key in ("DISPLAY", "XAUTHORITY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS", "SESSION_MANAGER"):
            child_env.pop(key, None)
        from hermes_cli._launchers import installation_command
        from bots.desktop.idle_watch import next_check_in
        from hermes_cli._startup_fast import project_root_str
        child_env.update({
            "HERMES_BD_PROFILE": _profile_name(),
            "HERMES_BD_DISPLAY_NUM": str(num),
            "HERMES_BD_SOCKET": str(sd / "rfb.sock"),
            "HERMES_BD_XAUTH": str(sd / "Xauthority"),
            "HERMES_BD_ENV_FILE": str(env_file),
            "HERMES_BD_CONFIG_HOME": str(sd / "xdg"),
            "HERMES_BD_GEOMETRY": geometry(),
            # The launcher's idle self-stop runs this package's idle_watch module through the install's stable
            # command (the ``hermes --run-module`` launcher on a store install, which follows Python pin changes
            # and picks the current dependency generation at every run; this interpreter elsewhere), in this
            # home, first once the screen could be due (nothing is idle at start). The screen outlives updates,
            # so the inherited PYTHONPATH generation is never pinned, and on a store install neither is this
            # interpreter.
            "HERMES_BD_IDLE_CMD": shlex.join(installation_command(
                Path(project_root_str()), module=next_check_in.__module__)),
            "HERMES_BD_HOME": str(get_hermes_home()),
            "HERMES_BD_IDLE_FIRST_DELAY": str(next_check_in(idle_stop_seconds(), 0.0)),
        })
        from browser.desktop_profile import dock_exec_line, dock_launch
        if (browser := dock_launch()) is not None:
            # The bare executable (the launcher checks it exists) and the ready-made, spec-quoted Exec= line.
            child_env["HERMES_BD_BROWSER_EXEC"] = browser[0]
            child_env["HERMES_BD_BROWSER_EXEC_LINE"] = dock_exec_line(*browser)
        if lock is not None:
            child_env["HERMES_BD_LOCK_FD"] = str(lock.fileno())
        # A new file per start: the log is a diagnostic for THIS launch, and nothing rotates it otherwise. Not
        # truncated in place: the old screen's idle check (in a session of its own) may still hold the old file
        # open, and its late write would land in this one behind a run of NUL bytes.
        (sd / "launcher.log").unlink(missing_ok=True)
        log = open(sd / "launcher.log", "wb")
        # The profile's screen outlives whichever CLI/gateway started it, on purpose: launcher.pid carries
        # (pid, create_time) so any later process reports/stops it, and the idle stop (idle_stop_minutes) ends it.
        proc = subprocess.Popen(  # windows-footgun: ok — Linux-only runtime (is_supported_host)
            ["bash", str(_LAUNCHER)], env=child_env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            pass_fds=() if lock is None else (lock.fileno(),),
            start_new_session=True, close_fds=True)  # detached-spawn: ok — per-profile screen, outlives its starter
        log.close()
        born = _create_time(proc.pid)
        (sd / "launcher.pid").write_text(f"{proc.pid} {born if born is not None else 0}", encoding="utf-8")
        if lock is not None:
            # health: allow PLC0415 -- Linux only (fcntl)
            from bots.desktop import screen_lock
            lock.truncate(0)
            lock.write(screen_lock.name((proc.pid, born or 0.0)))
            lock.flush()

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if _x_lock_pid(num) is not None:
                alloc.close()  # the number is Xvnc's now; other profiles may allocate (idempotent)
            if proc.poll() is not None:
                tail = (sd / "launcher.log").read_bytes()[-2000:].decode("utf-8", "replace")
                raise RuntimeError(f"Bot Desktop launcher exited with {proc.returncode}:\n{tail}")
            if env_file.exists() and (sd / "rfb.sock").exists():
                logger.info("Bot Desktop for profile %s up on :%s", _profile_name(), num)
                touch_activity()
                # The screen outlives this call but often not its starter (a gateway): once the launcher
                # ends, a stop from any other process would keep finding it as a zombie of this one.
                reap_in_background(proc)
                return status()
            time.sleep(0.1)
        # Giving up must take the launch down: left alone, the launcher publishes DISPLAY and rfb.sock a moment
        # later and a screen whose start() reported failure stays up as "running". The launcher is its own
        # session leader, so its group is exactly this launch (Xvnc, dbus, Xfce) and nothing else.
        _kill_group_then_wait(proc.pid, proc.pid)
        proc.wait()
        for name in ("launcher.pid", "env", "rfb.sock"):
            (sd / name).unlink(missing_ok=True)
        raise RuntimeError(f"Bot Desktop did not publish its display within {wait_seconds:.0f}s (see {sd / 'launcher.log'})")


def _sandbox_env(*, create: bool):
    """The terminal environment hosting this profile's screen, or None. ``create=False`` for status probes
    (a status call must never build a container)."""
    return placement.terminal_environment(create=create)


def _start_in_sandbox(wait_seconds: float, *, keep_binding: bool = False) -> DesktopStatus:
    """``keep_binding``: a registered provider serves this profile, so its binding is not a leftover."""
    from bots.desktop import sandbox_host
    env = _sandbox_env(create=True)
    if env is None:
        raise RuntimeError("the terminal backend's sandbox could not be started, so there is nowhere to put the screen")
    if not keep_binding:
        _leave_unregistered_owner()
    sd = state_dir()
    sd.mkdir(parents=True, exist_ok=True)
    os.chmod(sd, 0o700)
    with _flocked(sd / "start.lock"):
        # The dock's Browser icon runs the sandbox's own Playwright Chromium on the profile the agent's browser
        # uses there: the human's browser is the bot's browser, as on the host.
        from browser.desktop_profile import dock_exec_line
        exe = sandbox_host.chromium_executable(env)
        browser = (exe, dock_exec_line(exe, sandbox_host.browser_profile_dir(env), sandbox_bypass=True)) if exe else (None, None)
        published = sandbox_host.start(env, _profile_name(), geometry=geometry(), wait_seconds=max(wait_seconds, 20.0),
                                       browser_exec=browser[0], browser_exec_line=browser[1],
                                       on_new_screen=_hand_new_screen_to_agent)
    (sd / "env").write_text("".join(f"{k}={v}\n" for k, v in published.items()), encoding="utf-8")
    touch_activity()
    return status()


def _sandbox_published_env() -> dict[str, str]:
    """Published env of a sandbox-hosted screen (the caller saw the host-side marker written at start)."""
    from bots.desktop import sandbox_host
    env = _sandbox_env(create=False)
    if env is None:
        return {}
    return sandbox_host.published_env(env, _profile_name())


def stop(still_due: Optional[Callable[[], bool]] = None) -> bool:
    """Stop this profile's desktop; True when a running launcher (or the X server a dead one left behind)
    was signalled. ``still_due`` is asked again before anything is killed (under ``start.lock`` for a screen on
    this host); False there leaves the screen running. With ``still_due`` this is an idle stop and judges core's
    own screen only: a provider's screen is stopped by an explicit ``stop()``."""
    from bots.desktop import sandbox_host
    if still_due is None and (screen := screen_provider()) is not None:
        return _provider_stop(screen)
    if sandbox_host._read_marker() or placement.resolve().where == placement.TERMINAL:
        if still_due is not None and not still_due():
            return False
        # The marker names the sandbox that owns the screen; stop THAT one (re-attaching after a restart),
        # whatever the placement setting says now. A marker whose sandbox is gone is simply dropped.
        env = _owned_sandbox_env()
        stopped = sandbox_host.stop(env, _profile_name()) if env is not None else False
        if stopped is None:  # no answer from the sandbox: its screen may still be up
            return False
        sandbox_host._marker().unlink(missing_ok=True)
        for name in ("env", "activity"):
            (state_dir() / name).unlink(missing_ok=True)
        return stopped
    if not is_supported_host():
        return False
    sd = state_dir()
    sd.mkdir(parents=True, exist_ok=True)
    with _flocked(sd / "start.lock"):
        if still_due is not None and not still_due():
            logger.info("Bot Desktop for profile %s changed while the idle stop waited; kept", _profile_name())
            return False
        return _stop_locked(sd)


def _stop_locked(sd: Path) -> bool:
    pid = _launcher_pid()
    if pid is None:
        reaped = _reap_orphaned_server(sd)
        (sd / "env").unlink(missing_ok=True)
        return reaped
    # The launcher runs in its own session; killing the group takes Xvnc, dbus and Xfce with it.
    _kill_group_then_wait(pid, pid, grace=5.0)
    for name in ("launcher.pid", "env", "activity", "idle-watch.out"):
        (sd / name).unlink(missing_ok=True)
    return True
