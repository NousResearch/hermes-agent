"""Per-profile runtime and tmp dirs for browser-harness daemons (Browser Use mode).

The harness names a daemon by ``BU_NAME`` alone and reuses any live one in its runtime dir, which
defaults to one dir per OS user. Every profile (a multiplexed gateway's served profiles, and each
``hermes -p`` CLI, cron or one-shot process) therefore gets its own runtime dir (daemon sockets) and
tmp dir (screenshots, debug overlays, logs), so no profile drives a daemon attached to another's
browser. A runtime dir too long for a 64-character session's AF_UNIX socket moves to a private short
dir under ``$XDG_RUNTIME_DIR`` or the socket temp root.

``browser_use_cli._base_subprocess_env`` applies the result through ``namespace_harness_dirs``.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import stat
import sys
import time
from pathlib import Path
from typing import Optional

# browser_harness/_ipc.py: a shared runtime dir names a daemon socket ``<dir>/bu-<BU_NAME>.sock`` and
# BU_NAME may be 64 characters, so the dir gets sun_path (macOS 104 bytes, Linux 108, with the NUL)
# minus 73 (`/bu-` + 64 + `.sock`).
_MACOS_SOCKET_DIR_BUDGET = 103 - len("/bu-.sock") - 64
_LINUX_SOCKET_DIR_BUDGET = 107 - len("/bu-.sock") - 64


# The env keys that, with BU_NAME, identify one harness daemon (a profile's dirs are its own).
HARNESS_DIR_KEYS = ("BH_RUNTIME_DIR", "BH_RUNTIME_DIR_SHARED", "BH_TMP_DIR", "BH_TMP_DIR_SHARED")


def sidecar_daemon_name(name: str) -> str:
    """BU_NAME of the harness daemon serving the hybrid local sidecar. The daemon reads BU_CDP_* once at
    spawn and outlives the call, so sharing the cloud route's daemon would relay a private URL to the
    cloud browser it is already attached to. User session names cannot start with ``_``."""
    daemon = f"_local_{name or 'default'}"
    if len(daemon) <= 64:
        return daemon
    # Truncation would share a daemon (and its protected tabs) across sessions. The extra
    # underscore keeps this 64-character form disjoint from every short sidecar name.
    return "_local__" + hashlib.sha224(name.encode()).hexdigest()


def daemon_identity(env: dict) -> tuple[str, ...]:
    """``(*HARNESS_DIR_KEYS values, BU_NAME)`` of the daemon a call with ``env`` drives."""
    return (*(env.get(k, "") for k in HARNESS_DIR_KEYS), env.get("BU_NAME", "default"))


def daemon_env(env: dict, identity: tuple[str, ...]) -> dict:
    """``env`` re-pointed at the daemon ``identity`` names (its own dirs and BU_NAME)."""
    *dirs, name = identity
    target = {k: v for k, v in env.items() if k not in HARNESS_DIR_KEYS}
    target.update((k, v) for k, v in zip(HARNESS_DIR_KEYS, dirs) if v)
    return {**target, "BU_NAME": name}


def socket_dir_budget(platform: str) -> Optional[int]:
    """The runtime-dir byte budget on ``platform`` (a ``sys.platform`` value) where the harness binds
    AF_UNIX sockets, else None."""
    if platform == "darwin":
        return _MACOS_SOCKET_DIR_BUDGET
    if platform.startswith("linux"):
        return _LINUX_SOCKET_DIR_BUDGET
    return None  # Windows: the harness serves over loopback TCP (port files), no sun_path


def fits_socket_budget(resolved_dir: str, budget: Optional[int]) -> bool:
    """Whether a 64-character session's socket under ``resolved_dir`` (the absolute, symlink-resolved
    path the harness binds) fits ``budget``; no budget means no sun_path limit."""
    return budget is None or len(resolved_dir.encode()) <= budget


def harness_pid_file(env: dict, suffix: str = ".pid") -> Path:
    """Where the harness publishes the pid of the daemon a call with ``env`` drives
    (browser_harness ``_ipc``): always ``<runtime dir>/bu-<BU_NAME>.pid``, even with an explicit
    runtime dir. ``suffix`` names its sibling endpoint files
    (``.sock`` on POSIX, ``.port`` on Windows)."""
    isolated = env.get("BH_RUNTIME_DIR") or env.get("BH_TMP_DIR")
    runtime = Path(isolated).expanduser() if isolated else Path(_harness_home(env)) / "runtime"
    return runtime / f"bu-{env.get('BU_NAME', 'default')}{suffix}"


def harness_owner(env: dict) -> str:
    """browser_harness._ipc.owner() for the child, not the gateway's process environment."""
    return env.get("BH_OWNER") or env.get("CLAUDE_CODE_SESSION_ID") or env.get("CODEX_THREAD_ID") or "default"


def _ask_daemon(env: dict, request: dict, timeout: float) -> Optional[dict]:
    """One request to the live daemon a call with ``env`` drives; None when it does not answer."""
    token = None
    try:
        if sys.platform == "win32":  # loopback TCP + token from the port file
            record = json.loads(harness_pid_file(env, ".port").read_text(encoding="utf-8-sig"))
            token = record.get("token")
            conn = socket.create_connection(("127.0.0.1", int(record["port"])), timeout=timeout)
        else:
            conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # windows-footgun: ok — POSIX branch
            conn.settimeout(timeout)
            conn.connect(str(harness_pid_file(env, ".sock").resolve()))
        with conn:
            conn.settimeout(timeout)
            req = {**request, **({"token": token} if token else {})}
            conn.sendall((json.dumps(req) + "\n").encode())
            data = b""
            while not data.endswith(b"\n") and len(data) < 1 << 16:
                chunk = conn.recv(1 << 12)
                if not chunk:
                    break
                data += chunk
        reply = json.loads(data or b"{}")
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return reply if isinstance(reply, dict) and not reply.get("error") else None


def harness_current_target(env: dict, timeout: float = 2.0) -> Optional[str]:
    """Read the owner's existing target without creating one. Unlike ``current_tab``,
    ``connection_status`` never opens a blank tab for an owner without a current page.
    The daemon checks the target with CDP; a closed target gives an error, a blank one
    still has a target_id even though its page summary is null."""
    reply = _ask_daemon(env, {"meta": "connection_status", "owner": harness_owner(env)}, timeout)
    target = reply.get("target_id") if reply else None
    return target if isinstance(target, str) and target else None


def daemon_page_targets(env: dict, timeout: float = 2.0) -> Optional[set[str]]:
    """Open page target IDs on the browser of the daemon ``env`` names, read over its CDP bridge.
    ``None`` means the daemon could not be reached or answered unusably — never read that as an
    empty page list (doing so would treat unreachable tabs as closed and drop them from tracking)."""
    reply = _ask_daemon(env, {"method": "Target.getTargets", "owner": harness_owner(env)}, timeout)
    infos = (reply.get("result") or {}).get("targetInfos") if isinstance(reply, dict) else None
    if not isinstance(infos, list):
        return None
    return {t["targetId"] for t in infos
            if isinstance(t, dict) and t.get("type") == "page" and isinstance(t.get("targetId"), str)}


def close_daemon_targets(env: dict, target_ids, *, timeout: float = 5.0) -> Optional[set[str]]:
    """Close ``target_ids`` on ``env``'s harness daemon via browser-level ``Target.closeTarget``
    (sent through the daemon's own CDP bridge as ``env``'s ``BH_OWNER``, so owner-guarded daemons
    authorize the close and routes where Hermes never resolved a ``cdp_url`` — BU_AUTOSPAWN local
    discovery — still work) and return the IDs confirmed absent from the browser's own target
    list afterwards. Returns ``None`` when the daemon cannot be reached or its target list cannot
    be read back, so the caller keeps them tracked for a later pass. Only IDs in ``target_ids``
    (positively Hermes-created page targets) are ever sent a close."""
    wanted = {t for t in target_ids if isinstance(t, str) and t}
    if not wanted:
        return set()
    owner = harness_owner(env)
    live = daemon_page_targets(env, timeout=min(2.0, timeout))
    if live is None:
        return None
    deadline = time.monotonic() + timeout
    for tid in sorted(wanted & live):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        _ask_daemon(env, {"method": "Target.closeTarget", "owner": owner,
                          "params": {"targetId": tid}}, min(1.5, remaining))
    after = daemon_page_targets(env, timeout=min(2.0, max(0.2, deadline - time.monotonic())))
    if after is None:
        return None
    return wanted - after


def harness_endpoint(env: dict, timeout: float = 2.0) -> Optional[str]:
    """``host:port`` of the browser the live daemon was started for; None without a daemon or an endpoint."""
    reply = _ask_daemon(env, {"meta": "ping"}, timeout)
    endpoint = reply.get("endpoint") if reply else None
    return endpoint if isinstance(endpoint, str) and endpoint else None


def namespace_harness_dirs(env: dict, tag: str, home_env: Optional[dict] = None) -> None:
    """Give profile ``tag`` (its home key) its own harness runtime and tmp dirs in the child ``env``, under the
    harness home ``home_env`` (default ``env``) resolves."""
    root = _harness_home(env if home_env is None else home_env)
    leaf = f"p-{hashlib.sha256(tag.encode()).hexdigest()[:12]}"
    base = env.get("BH_RUNTIME_DIR") or env.get("BH_TMP_DIR") or str(Path(root) / "runtime")
    runtime = str(Path(base) / leaf)
    env["BH_RUNTIME_DIR"] = socket_fit_runtime_dir(runtime, base, tag)
    env["BH_RUNTIME_DIR_SHARED"] = "1"  # several BU_NAMEs share the dir: keep bu-<name> stems
    # Screenshots, debug overlays and daemon logs (paths.tmp_dir): the profile's own, never shared.
    env["BH_TMP_DIR"] = str(Path(env.get("BH_TMP_DIR") or str(Path(root) / "tmp")) / leaf)
    env["BH_TMP_DIR_SHARED"] = "1"


def _harness_home(env: dict) -> str:
    """browser-harness ``paths.home_dir()``, resolved against the child's env."""
    root = env.get("BH_HOME") or env.get("BROWSER_HARNESS_HOME")
    if not root:
        xdg = env.get("XDG_CONFIG_HOME")
        root = str(Path(xdg) / "browser-harness") if xdg else str(
            Path(env.get("HOME") or Path.home()) / ".config" / "browser-harness")
    return str(Path(root).expanduser())


def socket_fit_runtime_dir(runtime: str, base: str, tag: str) -> str:
    """``runtime`` unless the socket the harness binds under it would be too long for a 64-character
    session. The harness binds ``Path(BH_RUNTIME_DIR).expanduser().resolve()``, so the length is
    judged on that path (a short relative or symlinked spelling can still resolve deep); a dir that
    fits is returned as given. Otherwise the profile gets a private short dir
    (``_claim_short_dir``) keyed by base and profile; if none fits or can be claimed safely the long
    path stays (shorter names only)."""
    budget = socket_dir_budget(sys.platform)
    if fits_socket_budget(str(Path(runtime).expanduser().resolve()), budget):
        return runtime
    return _claim_short_dir(f"{base}\0{tag}", budget) or runtime


def _claim_short_dir(key: str, budget: Optional[int]) -> Optional[str]:
    """A private ``hbh-<12 hex>`` dir (keyed by uid and ``key``) that fits ``budget``: under the
    user's private ``$XDG_RUNTIME_DIR`` first, else the short socket temp root; None when no
    candidate fits or can be claimed safely."""
    from hermes_constants import socket_safe_tmpdir
    getuid = getattr(os, "getuid", lambda: 0)
    digest = hashlib.sha256(f"{getuid()}\0{key}".encode()).hexdigest()[:12]
    # socket_safe_tmpdir() caps the root at 50 bytes for Chrome's longer socket names; ours needs a
    # root of at most 17-21, which a Hermes scratch TMPDIR exceeds, so the sticky system root follows.
    # A container or macOS has no XDG_RUNTIME_DIR, which is why the shared roots stay as fallbacks.
    xdg = [xdg_dir] if (xdg_dir := private_user_runtime_dir()) else []
    roots = dict.fromkeys(os.path.realpath(r) for r in (*xdg, socket_safe_tmpdir(), "/tmp"))  # no-tmp: ok — AF_UNIX sun_path budget; dir claimed 0700 and ownership-checked
    for root in roots:
        short = os.path.join(root, f"hbh-{digest}")
        if fits_socket_budget(short, budget) and claim_private_dir(short):
            return short
    return None


def private_user_runtime_dir() -> Optional[str]:
    """``$XDG_RUNTIME_DIR`` (a system-unit gateway has none: ``/run/user/<uid>`` then) when it is
    what the spec promises: an absolute real directory owned by this uid with no group/other access,
    so no other user can pre-create a name inside it."""
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return None
    raw = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{getuid()}"
    if not os.path.isabs(raw):
        return None
    try:
        st = os.lstat(raw)
    except OSError:
        return None
    ours = stat.S_ISDIR(st.st_mode) and st.st_uid == getuid()
    return raw if ours and not st.st_mode & 0o077 else None


def claim_private_dir(path: str) -> bool:
    """Create ``path`` 0700, or accept an existing one only when it is a real directory (not a
    symlink) owned by this uid and closed to group/other: the temp root is world-writable, and the
    harness resolves symlinks and only chmods a dir it created itself."""
    try:
        os.mkdir(path, 0o700)
        return True
    except FileExistsError:
        pass
    except OSError:
        return False
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return (stat.S_ISDIR(st.st_mode) and st.st_uid == getattr(os, "getuid", lambda: -1)()
            and not st.st_mode & 0o077)
