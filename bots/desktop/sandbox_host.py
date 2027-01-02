"""Bot Desktop hosted INSIDE the configured terminal backend (docker / ssh / a plugin backend with streams).

Same launcher, same lease, same pane: only WHERE Xvnc + Xfce run changes. ``runtime`` decides between the
gateway host and this module via ``placement()``; callers keep using ``runtime.start/stop/status/desktop_env``.

Layout inside the sandbox, under ``<sandbox tmp>/hermes-bot-desktop/<profile>/``: ``launcher.sh`` (copied in
at start), ``env`` (published DISPLAY/XAUTHORITY/DBUS), ``rfb.sock`` (Xvnc's unix socket), ``launcher.pid``.
Host-side state under ``<HERMES_HOME>/bot-desktop/``: ``sandbox.json`` = ``{"env_key": ..., "display": ...}``
so status() knows which terminal environment owns the screen without re-deriving it.

The Desktop pane never sees a socket path: ``open_rfb_stream()`` returns a Popen whose stdin/stdout ARE the
RFB byte stream, relayed by a 15-line Python script inside the sandbox (python3 is in every sandbox image;
socat is not). cua-driver runs the same way: ``cua_invocation()`` is the docker/ssh prefix + the ``cua-driver``
command line (for the MCP server launch, the ``mcp`` args the sandbox's driver declares in its manifest).
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from agent.deadline import poll_until
from hermes_constants import get_hermes_home
from bots.desktop.lease import SANDBOX
from terminal_backends import streams
from tools.computer_use.cua_backend_driver import _CUA_DRIVER_ARGS, _json_object, _valid_mcp_args

logger = logging.getLogger(__name__)

# The user desktop processes run as inside the sandbox image. nikolaik (and hermes-sandbox:desktop on top of
# it) ships uid 1000 `pn`; a root Xvnc/Chromium/cua-driver is the wrong shape (Chromium refuses the sandbox,
# AT-SPI wants a user session). Falls back to the exec default when the image has no such user.
DESKTOP_USER = "pn"
_REQUIRED = ("Xvnc", "xfwm4", "xfce4-panel", "xfdesktop", "xfsettingsd", "dbus-run-session", "xauth", "xdpyinfo", "xprop")
SANDBOX_IMAGE_HINT = "nousresearch/hermes-sandbox:desktop"

_RELAY = (
    "import os,socket,sys,threading\n"
    "s=socket.socket(socket.AF_UNIX);s.connect(sys.argv[1])\n"
    "def up():\n"
    "  while True:\n"
    "    d=os.read(0,65536)\n"
    "    if not d: break\n"
    "    s.sendall(d)\n"
    "  s.shutdown(socket.SHUT_WR)\n"
    "threading.Thread(target=up,daemon=True).start()\n"
    "while True:\n"
    "  d=s.recv(65536)\n"
    "  if not d: break\n"
    "  os.write(1,d)\n"
)


def plugin_image_advice(backend: Optional[str]) -> Optional[str]:
    """How to get the desktop stack into a plugin backend's sandbox, or None for a built-in backend: a plugin
    picks its image through its own settings, so there is no ``terminal.<plugin>_image`` key to name."""
    from terminal_backends.config import _BUILTIN_BACKENDS
    if not backend or backend in _BUILTIN_BACKENDS:
        return None
    return (f"give the {backend} plugin's sandbox the desktop stack through the plugin's own image setting "
            f"({SANDBOX_IMAGE_HINT} has it)")


def _marker() -> Path:
    return get_hermes_home() / "bot-desktop" / "sandbox.json"


def _read_marker() -> dict[str, Any]:
    try:
        return json.loads(_marker().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def _owner_identity(env: Any) -> dict[str, Any]:
    """What the marker records about the sandbox hosting the screen, so a restarted gateway (empty terminal
    registry) can tell a still-running sandbox from one that was removed."""
    ident: dict[str, Any] = {"backend": type(env).__name__}
    container = getattr(env, "_container_id", None)
    if container:
        ident["container"] = container
        ident["docker"] = getattr(env, "_docker_exe", "docker")
    return ident


def screen_name(owner: dict[str, Any]) -> Optional[str]:
    """What the control lease calls a screen in this sandbox; None when the backend gives the sandbox no id."""
    return f"{SANDBOX}{owner['container']}" if owner.get("container") else None


_ALIVE_CACHE: dict[str, tuple[float, bool]] = {}


def marker_sandbox_alive(marker: dict[str, Any]) -> bool:
    """Whether the sandbox a marker names still exists. Docker: ``docker inspect`` on the recorded container
    (cached a few seconds; this sits on the browser's per-command path). Other backends (ssh host, apptainer
    instance) cannot be probed from here without their environment object: the re-attach's own
    ``published_env`` probe decides, so they read as alive."""
    container = marker.get("container")
    if not container:
        return True
    now = time.monotonic()
    cached = _ALIVE_CACHE.get(container)
    if cached and now - cached[0] < 5.0:
        return cached[1]
    try:
        proc = subprocess.run([marker.get("docker") or "docker", "inspect", "-f", "{{.State.Running}}", container],
                              capture_output=True, text=True, timeout=15, check=False, stdin=subprocess.DEVNULL)
        alive = proc.returncode == 0 and proc.stdout.strip() == "true"
    except (OSError, subprocess.TimeoutExpired):
        alive = False
    _ALIVE_CACHE[container] = (now, alive)
    return alive


def _remote_dir(env: Any, profile: str) -> str:
    return f"{streams.sandbox_temp_dir(env).rstrip('/')}/hermes-bot-desktop/{profile}"


def desktop_home(env: Any) -> str:
    """``$HOME`` of the user the desktop and the browser run as inside ``env`` (cached on the env). This
    is where state that must outlive a container stop goes: ``/tmp`` in the Docker backend is a 512 MB
    tmpfs that is emptied on every stop and shared with the sandbox's scratch, so a browser profile
    (logins, cookies) there would vanish and grow into that cap."""
    cached = getattr(env, "_bd_desktop_home", None)
    if cached:
        return cached
    proc = streams.run_in(env, ["bash", "-c", 'printf %s "$HOME"'], user=_user_for(env), timeout=15)
    home = proc.stdout.decode("utf-8", "replace").strip() if proc.returncode == 0 else ""
    if not home or not home.startswith("/"):
        home = f"/home/{DESKTOP_USER}" if _user_for(env) else "/root"
    env._bd_desktop_home = home
    return home


def browser_profile_dir(env: Any) -> str:
    """The ONE ``--user-data-dir`` the agent's browser and the dock's Browser icon share inside the
    sandbox (same rule as the host: two profiles would mean the human logs into a jar the bot never sees)."""
    return f"{desktop_home(env).rstrip('/')}/.hermes/bot-desktop/browser-profile"


# Playwright's Chromium folder is per arch: chrome-linux64 (x64), chrome-linux-arm64 (arm64), chrome-linux
# (older builds). One glob covers them all, the same one docker/sandbox-desktop-smoke.sh checks the image with.
_CHROMIUM_PROBE = (
    'for d in "${PLAYWRIGHT_BROWSERS_PATH:-}" /opt/playwright "$HOME/.cache/ms-playwright"; do'
    ' [ -n "$d" ] || continue;'
    ' for c in "$d"/chromium-*/chrome-linux*/chrome; do'
    ' [ -x "$c" ] && { printf %s "$c"; exit 0; }; done; done; exit 1'
)


def chromium_executable(env: Any) -> Optional[str]:
    """Path of the Playwright Chromium the agent's browser uses inside ``env`` (the dock's Browser icon must run
    the same binary), or None when the image has none. Cached on the env."""
    cached = getattr(env, "_bd_chromium", "unset")
    if cached != "unset":
        return cached
    proc = streams.run_in(env, ["bash", "-c", _CHROMIUM_PROBE], user=_user_for(env), timeout=20)
    exe = proc.stdout.decode("utf-8", "replace").strip() if proc.returncode == 0 else ""
    env._bd_chromium = exe or None
    return env._bd_chromium


_GRAB_SCRIPT = """
import io, sys
from PIL import ImageGrab
img = ImageGrab.grab(xdisplay=sys.argv[1])
img.thumbnail((int(sys.argv[2]), int(sys.argv[3])))
buf = io.BytesIO()
img.convert("RGB").save(buf, "JPEG", quality=int(sys.argv[4]), optimize=True)
sys.stdout.buffer.write(buf.getvalue())
"""


def grab_jpeg(env: Any, published: dict[str, str], max_size: tuple[int, int], quality: int) -> Optional[bytes]:
    """One JPEG of the sandbox screen, grabbed INSIDE the sandbox (the X socket and its cookie live there).
    Needs Pillow in the image (the published desktop image ships it); None when the grab fails."""
    display = published.get("DISPLAY")
    if not display:
        return None
    child_env = {k: v for k, v in published.items() if k in ("DISPLAY", "XAUTHORITY")}
    try:
        proc = streams.run_in(env, ["python3", "-c", _GRAB_SCRIPT, display, str(max_size[0]), str(max_size[1]),
                                    str(quality)], child_env=child_env, user=_user_for(env), timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("sandbox screen grab failed: %s", exc)
        return None
    if proc.returncode != 0 or not proc.stdout.startswith(b"\xff\xd8"):
        logger.debug("sandbox screen grab failed: %s", proc.stderr.decode("utf-8", "replace")[-300:])
        return None
    return proc.stdout


def _user_for(env: Any) -> Optional[str]:
    """DESKTOP_USER when the sandbox has it, else None (exec default). Cached on the env object."""
    cached = getattr(env, "_bd_desktop_user", "unset")
    if cached != "unset":
        return cached
    probe = streams.run_in(env, ["id", "-u", DESKTOP_USER], timeout=15)
    user = DESKTOP_USER if probe.returncode == 0 else None
    env._bd_desktop_user = user
    return user


def missing_binaries(env: Any) -> list[str]:
    script = "for b in " + " ".join(_REQUIRED) + '; do command -v "$b" >/dev/null 2>&1 || echo "$b"; done'
    proc = streams.run_in(env, ["bash", "-c", script], user=_user_for(env), timeout=20)
    return [b for b in proc.stdout.decode("utf-8", "replace").split() if b]


def _published(env: Any, rdir: str) -> dict[str, str]:
    proc = streams.run_in(env, ["bash", "-c", f"kill -0 $(cat {shlex.quote(rdir)}/launcher.pid 2>/dev/null) 2>/dev/null "
                                             f"&& test -S {shlex.quote(rdir)}/rfb.sock && cat {shlex.quote(rdir)}/env"],
                          user=_user_for(env), timeout=15)
    if proc.returncode != 0:
        return {}
    return parse_published(proc.stdout.decode("utf-8", "replace"))


# The keys launcher.sh writes into the env file (its `printf "DISPLAY=%s...` line inside the
# dbus-run-session block); a test runs the launcher and reads its file back, so the two stay in step.
# Only these keys are read back.
PUBLISHED_KEYS = ("DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS", "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
                  "XDG_DATA_HOME")
_X_DISPLAY = re.compile(r":[0-9]+(\.[0-9]+)?")
_REPORTED_DROPS: set[str] = set()  # key names already logged as dropped (each is reported once per process)
_REPORTED_DROPS_MAX = 64


def _valid_published(key: str, value: str) -> bool:
    if key not in PUBLISHED_KEYS or not value or not value.isprintable():
        return False
    return key != "DISPLAY" or _X_DISPLAY.fullmatch(value) is not None


def parse_published(text: str) -> dict[str, str]:
    """The launcher's env file read back from inside the sandbox. Only :data:`PUBLISHED_KEYS` with a non-empty,
    printable value are kept, and DISPLAY must be a plain X display (``:20``, ``:20.0``); any other line is
    dropped. Without a valid DISPLAY the screen counts as not published: ``{}``."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key, value = key.strip(), value.strip()
        if _valid_published(key, value):
            out[key] = value
            continue
        name = repr(key[:64])  # the name only, never the value
        if name not in _REPORTED_DROPS and len(_REPORTED_DROPS) < _REPORTED_DROPS_MAX:
            _REPORTED_DROPS.add(name)
            logger.warning("Bot Desktop: ignored %s in the sandbox screen's env file (not a key the launcher "
                           "writes, or not a valid value for it)", name)
    return out if "DISPLAY" in out else {}


def published_env(env: Any, profile: str) -> dict[str, str]:
    return _published(env, _remote_dir(env, profile))


def start(env: Any, profile: str, *, geometry: str, wait_seconds: float = 20.0,
          browser_exec: Optional[str] = None, browser_exec_line: Optional[str] = None,
          on_new_screen: Optional[Callable[[Optional[str]], None]] = None) -> dict[str, str]:
    """Bring the screen up inside ``env`` (idempotent); returns the published env. Raises RuntimeError naming
    the blocker. ``on_new_screen`` runs before a launch that found nothing of an earlier screen alive in this
    sandbox, with its :func:`screen_name`: a screen in any other sandbox may still be up."""
    rdir = _remote_dir(env, profile)
    live = _published(env, rdir)
    if live.get("DISPLAY"):
        # Adopting a screen the sandbox kept while this host's state was lost (fresh HERMES_HOME, a stop()
        # whose kill missed): without the marker, status/thumbnail/stop would not know it is ours.
        return _record(env, rdir, profile, live)
    leftovers = stop(env, profile)  # a dead launcher may have left Xvnc holding :20; the relaunch needs it gone
    if leftovers is None:
        raise RuntimeError("The terminal sandbox could not be checked for this agent's earlier screen, so no new one "
                           "was started. Try again in a moment.")
    missing = missing_binaries(env)
    if missing:
        advice = plugin_image_advice(getattr(env, "_hermes_backend_name", None)) or (
            f"use {SANDBOX_IMAGE_HINT} (the default sandbox base plus the desktop stack) as "
            f"terminal.docker_image / modal_image")
        raise RuntimeError(
            f"Bot Desktop needs {', '.join(missing)} inside the terminal backend's sandbox. The configured image "
            f"does not have them; {advice}, or set bot_desktop.placement: gateway.")
    if on_new_screen is not None and not leftovers:
        on_new_screen(screen_name(_owner_identity(env)))
    user = _user_for(env)
    launcher = (Path(__file__).with_name("launcher.sh").read_bytes())
    wallpaper = Path(__file__).with_name("wallpaper.png").read_bytes()
    seed = (
        f"set -e; rm -rf {shlex.quote(rdir)}; mkdir -p {shlex.quote(rdir)}; cd {shlex.quote(rdir)};"
        f" echo {shlex.quote(base64.b64encode(launcher).decode())} | base64 -d > launcher.sh;"
        f" echo {shlex.quote(base64.b64encode(wallpaper).decode())} | base64 -d > wallpaper.png;"
        " chmod 0700 . launcher.sh"
    )
    proc = streams.run_in(env, ["bash", "-c", seed], user=user, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"could not seed the sandbox desktop dir: {proc.stderr.decode('utf-8', 'replace')[-500:]}")
    num = 20  # one profile per sandbox; the launcher's stale-lock logic handles a leftover :20
    child_env = {
        "HERMES_BD_PROFILE": profile, "HERMES_BD_DISPLAY_NUM": str(num), "HERMES_BD_SOCKET": f"{rdir}/rfb.sock",
        "HERMES_BD_XAUTH": f"{rdir}/Xauthority", "HERMES_BD_ENV_FILE": f"{rdir}/env",
        "HERMES_BD_CONFIG_HOME": f"{rdir}/xdg", "HERMES_BD_GEOMETRY": geometry, "HERMES_BD_WALLPAPER": f"{rdir}/wallpaper.png",
    }
    if browser_exec and browser_exec_line:
        child_env["HERMES_BD_BROWSER_EXEC"] = browser_exec
        child_env["HERMES_BD_BROWSER_EXEC_LINE"] = browser_exec_line
    # The launcher must outlive this exec (docker exec / ssh) and be its own session so stop() can take the
    # whole group (Xvnc, dbus, Xfce) with one kill. `setsid -f` forks, so `$!` would be the wrong pid: the
    # launcher records ITS OWN pid (= its session id) before doing anything else.
    spawn = (f"cd {shlex.quote(rdir)} && setsid -f bash -c "
             f"'echo $$ > launcher.pid; exec bash launcher.sh' > launcher.log 2>&1 < /dev/null; "
             f"for _ in 1 2 3 4 5 6 7 8 9 10; do [ -s launcher.pid ] && break; sleep 0.1; done; [ -s launcher.pid ]")
    proc = streams.run_in(env, ["bash", "-c", spawn], child_env=child_env, user=user, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"sandbox desktop launcher did not start: {proc.stderr.decode('utf-8', 'replace')[-500:]}")
    def _live_display() -> dict[str, str] | None:
        live = _published(env, rdir)
        return live if live.get("DISPLAY") else None

    live = poll_until(_live_display, wait_seconds, 0.25)
    if live:
        logger.info("Bot Desktop for profile %s up inside %s on %s", profile, type(env).__name__, live["DISPLAY"])
        return _record(env, rdir, profile, live)
    tail = streams.run_in(env, ["tail", "-c", "2000", f"{rdir}/launcher.log"], user=user, timeout=10).stdout
    stop(env, profile)
    raise RuntimeError(f"sandbox desktop did not publish its display within {wait_seconds:.0f}s:\n"
                       f"{tail.decode('utf-8', 'replace')}")


def _record(env: Any, rdir: str, profile: str, live: dict[str, str]) -> dict[str, str]:
    _marker().parent.mkdir(parents=True, exist_ok=True)
    _marker().write_text(json.dumps({"display": live["DISPLAY"], "dir": rdir, "profile": profile,
                                     **_owner_identity(env)}), encoding="utf-8")
    return live


def stop(env: Any, profile: str) -> Optional[bool]:
    """Kill the launcher's session (Xvnc, dbus, Xfce, anything the desktop spawned) and, as a backstop, every
    process still holding this profile's rfb.sock or Xauthority path (a launcher that lost its pid file left
    an Xvnc that 'Server is already active for display 20' on the next start). True when something was live, False
    when the sandbox answered that nothing was, None when it gave no answer: then the marker stays, since its
    screen may still be up. The search reads /proc itself (not every image has ``pgrep``) and skips the commands
    that carry this script, which name the path too."""
    rdir = _remote_dir(env, profile)
    q = shlex.quote(rdir)
    script = f"""
r={q}
command -v grep >/dev/null && [ -r "/proc/$$/cmdline" ] || exit 3
[ ! -e "$r/launcher.pid" ] || [ -r "$r/launcher.pid" ] || exit 3
own=" "; p=$$
while [ "${{p:-0}}" -gt 1 ]; do
  own="$own$p "; up=
  while read -r k v; do [ "$k" = PPid: ] && up=$v; done < "/proc/$p/status"
  p=$up
done 2>/dev/null
held() {{ grep -alsF -- "$r/" /proc/[0-9]*/cmdline; }}
each() {{
  for f in $(held); do
    d=${{f%/cmdline}}; pid=${{d#/proc/}}
    case "$own" in *" $pid "*) continue ;; esac
    [ -e "$d" ] && {{ live=1; kill "$1" "$pid" 2>/dev/null; }}
  done
}}
live=0
p=$(cat "$r/launcher.pid" 2>/dev/null)
if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then live=1; kill -TERM -- -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null; fi
each -TERM
sleep 0.5
each -KILL
rm -f "$r/env" "$r/launcher.pid" "$r/rfb.sock"
echo "screen-was-live=$live"
"""
    try:
        proc = streams.run_in(env, ["bash", "-c", script], user=_user_for(env), timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Bot Desktop: the sandbox could not be checked for a running screen: %s", exc)
        return None
    answer = re.search(rb"^screen-was-live=([01])$", proc.stdout, re.MULTILINE)
    if answer is None:  # the exit code cannot tell: `docker exec` has the same ones for its own errors
        logger.warning("Bot Desktop: the sandbox could not be checked for a running screen (exit %s): %s",
                       proc.returncode, proc.stderr.decode("utf-8", "replace")[-300:])
        return None
    _marker().unlink(missing_ok=True)
    return answer[1] == b"1"


def open_rfb_stream(env: Any, profile: str) -> subprocess.Popen:
    """Popen whose stdin/stdout carry the RFB bytes of the sandbox's Xvnc."""
    rdir = _remote_dir(env, profile)
    return streams.open_stream(env, ["python3", "-c", _RELAY, f"{rdir}/rfb.sock"], user=_user_for(env))


def _sandbox_mcp_args(env: Any, published: dict[str, str], user: Optional[str]) -> list[str]:
    """The MCP args the SANDBOX's driver declares in ``cua-driver manifest`` (``mcp_invocation.args``), as the
    local path asks the host driver (``cua_backend_driver._resolve_mcp_invocation``). cua-driver 0.77+ serves a
    packed surface from bare ``mcp`` and the per-action tools Hermes calls (with their ``delivery_mode``
    schemas) only under ``--legacy-mcp``; without the manifest's args every foreground rung is refused.
    Falls back to ``["mcp"]`` for a driver without the verb or on any probe failure."""
    try:  # a failed discovery hop must not stop the driver from starting
        proc = streams.run_in(env, ["cua-driver", "manifest"], child_env=published, user=user, timeout=6.0)
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        logger.debug("sandbox cua-driver manifest probe failed: %s", e)
        return list(_CUA_DRIVER_ARGS)
    out = proc.stdout.decode("utf-8", "replace").strip() if proc.returncode == 0 and proc.stdout else ""
    args = _valid_mcp_args((_json_object(out) or {}).get("mcp_invocation")) if out else None
    return list(_CUA_DRIVER_ARGS) if not args else args


def cua_invocation(env: Any, published: dict[str, str], argv: list[str], *, interactive: bool,
                   resolve_mcp: bool = False) -> tuple[str, list[str]]:
    """``(command, args)`` running ``argv`` (a ``cua-driver`` command line) on the sandbox display: the backend's
    exec prefix with ``published`` exported first. ``interactive`` holds stdin open for the stdio server
    (``mcp``); a one-shot (``call``) does not need it. With ``resolve_mcp`` (the session's real launch, not a
    placement check), a ``cua-driver mcp …`` command line is rewritten to the sandbox driver's declared
    ``mcp_invocation`` args, keeping the caller's extra flags (``--no-overlay``)."""
    user = _user_for(env)
    if resolve_mcp and list(argv[:2]) == ["cua-driver", "mcp"]:
        declared = _sandbox_mcp_args(env, published, user)
        argv = ["cua-driver", *declared, *(a for a in argv[2:] if a not in declared)]
    command = streams.remote_command(env, argv, child_env=published, user=user, interactive=interactive)
    if command is None:
        raise RuntimeError(f"{type(env).__name__} cannot host cua-driver")
    return command[0], command[1:]


def cua_client_env(env: Any) -> dict[str, str]:
    """Environment for the LOCAL client (``docker``, ``ssh``, a plugin's) of :func:`cua_invocation`: what every other
    command into this sandbox gets, so a client that finds its daemon or agent through ``HOME``, ``DOCKER_HOST`` or
    ``SSH_AUTH_SOCK`` reaches it for cua-driver too. Callers still strip Hermes secrets. The gateway's session type is
    left out: a client that hands its environment on (singularity) would point the driver at a Wayland seat, and
    unlike ``DISPLAY`` the published values do not override it."""
    client_env = streams._client_env(env)
    return {k: v for k, v in (os.environ if client_env is None else client_env).items()
            if k not in {"WAYLAND_DISPLAY", "XDG_SESSION_TYPE"}}
