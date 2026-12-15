"""Approved dev servers per checkout: start, readiness, log, restart and stop.

A server is a background process in the shared process registry (so it also shows wherever
background processes are listed), spawned with its lane's env. This module remembers which
processes IT started for each (profile, checkout), and list/stop/restart act on the calling
profile's records only: never on a port's holder, a command line match, a process another chat
started, or another profile's server in the same checkout. A server is Ready only once a process
in its own tree listens on its URL's address (127.0.0.1, or a wildcard covering it), and only while
it still does: another program answering there is not it.
"""

from __future__ import annotations

import hashlib
import os
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field

import psutil

from agent.memory_provider import spawn_context_thread
from hermes_constants import hermes_home_key
from terminal_backends.process_registry import process_registry
from tools.preview_servers.namespace import (
    LOOPBACK_HOST,
    LaneNamespace,
    checkout_root,
    lane_name,
    lane_namespace,
    port_free,
)
from tools.preview_servers.recipes import Recipe, discover_recipes, trust_recipe, trusted_recipe_ids

READY_TIMEOUT_SECONDS = 60.0
_POLL_SECONDS = 0.4
_PORT_RETRIES = 3
_LOG_TAIL_CHARS = 4000
_ACCEPT_SECONDS = 1.5  # an event loop accepts at once; http.server's poll loop within 0.5 s
# IPv4 listener addresses that serve http://127.0.0.1:<port>: the address itself or the IPv4 wildcard.
_SERVES_URL = frozenset({LOOPBACK_HOST, "0.0.0.0", "::ffff:127.0.0.1"})
# The IPv6 wildcard serves it too, but only while dual-stack; one that opted out (IPV6_V6ONLY) does not.
_DUAL_STACK_WILDCARD = "::"
# What a kill reports when the process is gone; anything else (survivors, a scope that would not stop)
# means it may still run.
_KILLED = frozenset({"killed", "already_exited", "not_found"})


class ApprovalRequired(Exception):
    """The recipe has not been approved for this repository; the caller must show it and ask."""

    def __init__(self, recipe: Recipe):
        super().__init__(f"approve `{recipe.command}` in {recipe.cwd} first")
        self.recipe = recipe


@dataclass
class _Server:
    id: str
    scope: tuple[str, str]  # (profile home key, checkout)
    checkout: str
    recipe: Recipe
    namespace: LaneNamespace
    process_id: str = ""
    state: str = "starting"
    error: str = ""
    generation: int = 0
    port_attempts: int = 0
    started_at: float = field(default_factory=time.time)
    # Acquire before _lock, never while holding it. Unrelated servers can still stop in parallel.
    lifecycle: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


_lock = threading.Lock()
_servers: dict[tuple[str, str], dict[str, _Server]] = {}


def _scope(cwd: str) -> tuple[str, str]:
    """The calling profile's records for *cwd*'s checkout (RPCs run inside the profile's scope)."""
    return hermes_home_key(), checkout_root(cwd)


def _live_ports(scope: tuple[str, str], *, skip: str = "") -> frozenset[int]:
    return frozenset(s.namespace.port for s in _servers.get(scope, {}).values()
                     if s.id != skip and s.state in ("starting", "ready"))


def _spawn(server: _Server, avoid: frozenset[int], *, keep: int | None = None) -> None:
    """Start *server*'s recipe on a free port of its lane (*keep*, its current one, while that is
    free) and arm its readiness watch."""
    server.namespace = lane_namespace(server.checkout, key=server.recipe.id, avoid=avoid, keep=keep)
    # The user started it, not a turn: its own owner key, and no agent lifecycle sweep (session end,
    # turn timeout, agent close) stops it; an explicit kill still does.
    profile_tag = hashlib.sha256(server.scope[0].encode("utf-8")).hexdigest()[:6]
    owner = f"preview-servers:{profile_tag}:{server.namespace.name}"
    session = process_registry.spawn_local(
        server.recipe.command, cwd=os.path.join(server.checkout, server.recipe.cwd), task_id=owner,
        owner_task_id=owner, session_key=owner, env_vars=server.namespace.env(), persist_on_release=True)
    server.process_id, server.state, server.error = session.id, "starting", ""
    server.generation += 1
    spawn_context_thread(target=_watch, args=(server, server.generation), daemon=True,
                         name=f"preview-ready-{server.id}").start()


def _answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1.0):
            return True
    except urllib.error.HTTPError:
        return True  # any HTTP answer, 404 included, means the server is up
    except (OSError, ValueError):
        return False


def _tree_listeners(pid: int | None, port: int) -> set[str] | None:
    """The addresses *pid* or a descendant listens on at *port*; None when the OS will not say."""
    if not pid:
        return None
    try:
        root = psutil.Process(pid)
        tree = [root, *root.children(recursive=True)]
    except psutil.Error:
        return None
    found: set[str] = set()
    for proc in tree:
        try:
            connections = proc.net_connections(kind="inet")
        except psutil.Error:  # a child exited mid-walk, or the OS hides its table
            continue
        found.update(c.laddr.ip for c in connections
                     if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port)
    return found


def _tree_accepts_url(pid: int, port: int) -> bool:
    """Connect to the URL's address and look for the accepted end in *pid*'s own tree. Only our
    processes' sockets are read, so this holds where the OS hides other processes' owners; no
    sighting (an IPv6-only socket, another program answering, nothing accepting) is never ours."""
    try:
        with socket.create_connection((LOOPBACK_HOST, port), timeout=1.0) as probe:
            mine = probe.getsockname()[1]
            deadline = time.monotonic() + _ACCEPT_SECONDS
            while time.monotonic() < deadline:
                root = psutil.Process(pid)
                for proc in (root, *root.children(recursive=True)):
                    try:
                        if any(c.laddr and c.laddr.port == port and c.raddr and c.raddr.port == mine
                               for c in proc.net_connections(kind="inet")):
                            return True
                    except psutil.Error:
                        continue
                time.sleep(0.05)
    except (OSError, psutil.Error):
        return False
    return False


def _tree_listens(pid: int | None, port: int) -> bool | None:
    """Whether *pid*'s tree listens where its URL points (not merely on the same port number). An IPv6
    wildcard counts only once our tree is seen accepting a connection to the IPv4 URL: dual-stack it
    does, IPv6-only it cannot (the URL then reaches whatever else holds that address)."""
    listeners = _tree_listeners(pid, port)
    if not pid or listeners is None:
        return None
    if listeners & _SERVES_URL:
        return True
    if _DUAL_STACK_WILDCARD not in listeners:
        return False
    # A bound socket can queue connections before the application starts accepting.
    # Until we observe the accepted end, neither ownership nor a collision is proven.
    return True if _tree_accepts_url(pid, port) else None


def _accepts(port: int) -> bool:
    """Something accepts connections on loopback *port* (a connect: never races the server's bind)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        return probe.connect_ex((LOOPBACK_HOST, port)) == 0


def _holder(pid: int | None, port: int) -> str:
    """``ours`` (our tree listens), ``foreign`` (another process does) or ``none`` yet."""
    listening = _tree_listens(pid, port)
    if listening:
        return "ours"
    if listening is None or not _accepts(port):
        return "none"
    # Our server may have started listening between the two reads: ask once more before blaming.
    listening = _tree_listens(pid, port)
    if listening is None:
        return "none"
    return "ours" if listening else "foreign"


def _watch(server: _Server, generation: int) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        with _lock:
            if server.generation != generation or server.state != "starting":
                return
        proc = process_registry.get(server.process_id)
        if proc is None or proc.exited:
            _exited_before_ready(server, generation, proc)
            return
        holder = _holder(proc.pid, server.namespace.port)
        if holder == "foreign":
            _port_taken(server, generation)
            return
        if holder == "ours" and _answers(server.namespace.url):
            with _lock:
                if server.generation == generation and server.state == "starting":
                    server.state = "ready"
            return
        time.sleep(_POLL_SECONDS)
    proc = process_registry.get(server.process_id)
    listeners = _tree_listeners(proc.pid if proc is not None else None, server.namespace.port) or set()
    elsewhere = sorted(listeners - _SERVES_URL)  # an IPv6-only wildcard included
    with _lock:
        if server.generation == generation and server.state == "starting":
            server.state, server.error = "failed", (
                f"it listens on {elsewhere[0]}:{server.namespace.port}, not on {server.namespace.url}" if elsewhere
                else f"no answer on {server.namespace.url} after {int(READY_TIMEOUT_SECONDS)}s")


def _respawn_elsewhere(server: _Server) -> bool:
    """Relaunch on another port of the lane when retries remain (caller holds the lock)."""
    if server.port_attempts >= _PORT_RETRIES:
        return False
    server.port_attempts += 1
    _spawn(server, _live_ports(server.scope, skip=server.id) | {server.namespace.port})
    return True


def _kill(server: _Server, source: str) -> str:
    """Stop *server*'s process (never under ``_lock``: a kill can wait out shutdown grace periods).
    Returns why it may still be running, '' once it is gone."""
    result = process_registry.kill_process(server.process_id, source=source)
    if result.get("status") in _KILLED and not result.get("scope_stop_failed"):
        return ""
    return str(result.get("error") or f"systemd scope {result.get('scope_stop_failed')} did not stop")


def _kept_running(server: _Server, why: str) -> str:
    """Record a shutdown that left *server*'s process alive (caller holds the lock): the record stays,
    so the process stays listed and stoppable, and a starting server whose watch was retired fails."""
    server.error = f"could not stop it: {why}"
    if server.state == "starting":
        server.state = "failed"
    return server.error


def _port_taken(server: _Server, generation: int) -> None:
    """Another program listens on our port while our server is still starting: stop OUR process and
    relaunch it on the next port, so the URL shown is never someone else's server."""
    with server.lifecycle:
        with _lock:
            if server.generation != generation or server.state != "starting":
                return
            server.generation += 1  # retire this watch before its process goes away
            retired = server.generation
        why = _kill(server, "preview.servers.port_taken")
        with _lock:
            if server.generation != retired:  # the user restarted or stopped it meanwhile
                return
            if why:
                _kept_running(server, why)
            elif not _respawn_elsewhere(server):
                server.state, server.error = "failed", f"port {server.namespace.port} is in use by another process"


def _exited_before_ready(server: _Server, generation: int, proc) -> None:
    """Retry on the next port when another process took ours in the meantime, else report the exit."""
    code = getattr(proc, "exit_code", None)
    with _lock:
        if server.generation != generation or server.state != "starting":
            return
        taken = not port_free(server.namespace.port)
        if taken and _respawn_elsewhere(server):
            return
        server.state = "failed"
        server.error = (f"port {server.namespace.port} is in use by another process" if taken
                        else f"exited with code {code}" if code is not None else "exited before it was ready")


def _find_recipe(checkout: str, recipe_id: str) -> Recipe:
    recipe = next((r for r in discover_recipes(checkout) if r.id == recipe_id), None)
    if recipe is None:
        raise ValueError(f"no launch command {recipe_id!r} in {checkout}")
    return recipe


def _checked_recipe(checkout: str, recipe_id: str, approve: bool) -> Recipe:
    """The recipe, refused unless approved; ``approve`` (the user's click) records the approval first."""
    recipe = _find_recipe(checkout, recipe_id)
    if recipe.id not in trusted_recipe_ids():
        if not approve:
            raise ApprovalRequired(recipe)
        trust_recipe(checkout, recipe)
    return recipe


def _relaunch(server: _Server, recipe: Recipe, source: str) -> dict:
    """Stop *server*'s process and start *recipe* in its place: same id, and the same address while
    that is free. A process that would not stop is never replaced by a second copy."""
    with server.lifecycle:
        with _lock:
            if _servers.get(server.scope, {}).get(server.id) is not server:
                raise ValueError(f"no server {server.id!r} in {server.checkout}")
            server.generation += 1  # retire the old watch before its process goes away
        why = _kill(server, source)
        with _lock:
            if why:
                raise RuntimeError(_kept_running(server, why))
            server.recipe, server.port_attempts = recipe, 0
            _spawn(server, _live_ports(server.scope, skip=server.id), keep=server.namespace.port)
            return _row(server)


def start_server(cwd: str, recipe_id: str, *, approve: bool = False) -> dict:
    """Start an approved recipe in *cwd*'s checkout (``approve`` records the user's approval first).
    A recipe this profile already runs there is returned, never started twice; one whose server
    failed relaunches that server."""
    scope = _scope(cwd)
    checkout = scope[1]
    recipe = _checked_recipe(checkout, recipe_id, approve)
    with _lock:
        existing = next((s for s in _servers.get(scope, {}).values() if s.recipe.id == recipe.id), None)
        failed = existing is not None and _row(existing)["state"] == "failed"
    if failed:
        return _relaunch(existing, recipe, "preview.servers.start")
    with _lock:
        existing = next((s for s in _servers.get(scope, {}).values() if s.recipe.id == recipe.id), None)
        if existing is None:
            existing = _Server(id=uuid.uuid4().hex[:10], scope=scope, checkout=checkout, recipe=recipe,
                               namespace=lane_namespace(checkout, key=recipe.id))
            _spawn(existing, _live_ports(scope))
            _servers.setdefault(scope, {})[existing.id] = existing
        return _row(existing)


def restart_server(cwd: str, server_id: str, *, approve: bool = False) -> dict:
    """Relaunch one of this profile's servers, re-checking that its command is still approved
    (``approve``: the user just approved it again on the card)."""
    scope = _scope(cwd)
    with _lock:
        server = _servers.get(scope, {}).get(server_id)
    if server is None:
        raise ValueError(f"no server {server_id!r} in {scope[1]}")
    recipe = _checked_recipe(scope[1], server.recipe.id, approve)
    return _relaunch(server, recipe, "preview.servers.restart")


def stop_servers(cwd: str, server_id: str | None = None) -> int:
    """Stop this profile's servers in the checkout (one, or all): only processes it started here.
    Returns how many stopped; raises RuntimeError naming any that kept running, which stay listed."""
    scope = _scope(cwd)
    with _lock:
        owned = _servers.get(scope, {})
        targets = [owned[server_id]] if server_id in owned else [] if server_id else list(owned.values())
    survivors = []
    stopped = 0
    for server in targets:
        with server.lifecycle:
            with _lock:
                if _servers.get(scope, {}).get(server.id) is not server:
                    continue
                server.generation += 1  # retire its watch before the process goes away
            why = _kill(server, "preview.servers.stop")
            with _lock:
                if why:
                    survivors.append(f"`{server.recipe.command}` {_kept_running(server, why)}")
                else:
                    _servers[scope].pop(server.id)
                    stopped += 1
    if survivors:
        raise RuntimeError("; ".join(survivors))
    return stopped


def _lapsed(server: _Server, proc) -> str:
    """Why a Ready server is not serving its URL now ('' while it is). Read on every listing, never
    stored: a server that rebinds after a reload is Ready again on the next one."""
    if server.state != "ready":
        return ""
    if proc is None or proc.exited:
        return f"exited with code {getattr(proc, 'exit_code', None)}"
    # Only a certain loss lapses it: an IPv6 wildcard still open was verified at readiness, and a busy
    # server not accepting a probe right now is no evidence it left.
    listeners = _tree_listeners(proc.pid, server.namespace.port)
    if listeners is not None and not listeners & (_SERVES_URL | {_DUAL_STACK_WILDCARD}):
        return f"nothing it started listens on {server.namespace.url} any more"
    return ""


def _row(server: _Server) -> dict:
    proc = process_registry.get(server.process_id)
    exited = proc is None or proc.exited
    lapsed = _lapsed(server, proc)
    state = "failed" if lapsed else server.state
    error = server.error or lapsed
    return {
        "id": server.id, "recipe_id": server.recipe.id, "command": server.recipe.command, "cwd": server.recipe.cwd,
        "url": server.namespace.url, "port": server.namespace.port, "lane": server.namespace.name, "state": state,
        "error": error, "process_id": server.process_id,
        "exit_code": getattr(proc, "exit_code", None) if exited else None,
        "log_tail": ((proc.output_buffer or "") if proc is not None else "")[-_LOG_TAIL_CHARS:],
    }


def snapshot(cwd: str) -> dict:
    """The checkout's lane, its launch commands (approved or not) and the servers this profile
    started here."""
    scope = _scope(cwd)
    checkout = scope[1]
    trusted = trusted_recipe_ids()
    recipes = [{"id": r.id, "command": r.command, "cwd": r.cwd, "source": r.source, "approved": r.id in trusted}
               for r in discover_recipes(checkout)]
    with _lock:
        servers = [_row(s) for s in _servers.get(scope, {}).values()]
    return {"checkout": checkout, "lane": lane_name(checkout),
            "recipes": recipes, "servers": servers}
