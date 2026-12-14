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
# Listener addresses that serve http://127.0.0.1:<port>: the address itself, or a wildcard (an IPv6
# wildcard takes IPv4 too unless the socket opted out, which dev servers do not).
_SERVES_URL = frozenset({LOOPBACK_HOST, "0.0.0.0", "::", "::ffff:127.0.0.1"})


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


_lock = threading.Lock()
_servers: dict[tuple[str, str], dict[str, _Server]] = {}


def _scope(cwd: str) -> tuple[str, str]:
    """The calling profile's records for *cwd*'s checkout (RPCs run inside the profile's scope)."""
    return hermes_home_key(), checkout_root(cwd)


def _live_ports(scope: tuple[str, str], *, skip: str = "") -> frozenset[int]:
    return frozenset(s.namespace.port for s in _servers.get(scope, {}).values()
                     if s.id != skip and s.state in ("starting", "ready"))


def _spawn(server: _Server, avoid: frozenset[int]) -> None:
    """Start *server*'s recipe on a free port of its lane and arm its readiness watch."""
    server.namespace = lane_namespace(server.checkout, key=server.recipe.id, avoid=avoid)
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


def _tree_listens(pid: int | None, port: int) -> bool | None:
    """Whether *pid*'s tree listens where its URL points (not merely on the same port number)."""
    listeners = _tree_listeners(pid, port)
    return None if listeners is None else bool(listeners & _SERVES_URL)


def _accepts(port: int) -> bool:
    """Something accepts connections on loopback *port* (a connect: never races the server's bind)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        return probe.connect_ex((LOOPBACK_HOST, port)) == 0


def _holder(pid: int | None, port: int) -> str:
    """``ours`` (our tree listens), ``foreign`` (another process does) or ``none`` yet."""
    if _tree_listens(pid, port):
        return "ours"
    if not _accepts(port):
        return "none"
    # Our server may have started listening between the two reads: ask once more before blaming.
    return "ours" if _tree_listens(pid, port) else "foreign"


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
    elsewhere = sorted(listeners - _SERVES_URL)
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


def _port_taken(server: _Server, generation: int) -> None:
    """Another program listens on our port while our server is still starting: stop OUR process and
    relaunch it on the next port, so the URL shown is never someone else's server."""
    with _lock:
        if server.generation != generation or server.state != "starting":
            return
        server.generation += 1  # retire this watch before its process goes away
        process_registry.kill_process(server.process_id, source="preview.servers.port_taken")
        if not _respawn_elsewhere(server):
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
    """Stop *server*'s process and start *recipe* in its place, same id (caller holds the lock)."""
    server.generation += 1  # retire the old watch before its process goes away
    process_registry.kill_process(server.process_id, source=source)
    server.recipe, server.port_attempts = recipe, 0
    _spawn(server, _live_ports(server.scope, skip=server.id))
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
        if existing is not None and _row(existing)["state"] == "failed":
            return _relaunch(existing, recipe, "preview.servers.start")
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
    with _lock:
        if _servers.get(scope, {}).get(server_id) is not server:
            raise ValueError(f"no server {server_id!r} in {scope[1]}")
        return _relaunch(server, recipe, "preview.servers.restart")


def stop_servers(cwd: str, server_id: str | None = None) -> int:
    """Stop this profile's servers in the checkout (one, or all): only processes it started here."""
    scope = _scope(cwd)
    with _lock:
        owned = _servers.get(scope, {})
        targets = [owned[server_id]] if server_id in owned else [] if server_id else list(owned.values())
        for server in targets:
            server.generation += 1
            process_registry.kill_process(server.process_id, source="preview.servers.stop")
            owned.pop(server.id, None)
    return len(targets)


def _lapsed(server: _Server, proc) -> str:
    """Why a Ready server is not serving its URL now ('' while it is). Read on every listing, never
    stored: a server that rebinds after a reload is Ready again on the next one."""
    if server.state != "ready":
        return ""
    if proc is None or proc.exited:
        return f"exited with code {getattr(proc, 'exit_code', None)}"
    if _tree_listens(proc.pid, server.namespace.port) is False:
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
