"""Approved dev servers per checkout: start, readiness, log, restart and stop.

A server is a background process in the shared process registry (so it also shows wherever
background processes are listed), spawned with its lane's env. This module remembers which
processes IT started for each checkout, and stop/restart act on those records only: never on a
port's holder, a command line match, or a process another chat started.
"""

from __future__ import annotations

import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field

from agent.memory_provider import spawn_context_thread
from tools.preview_servers.namespace import LaneNamespace, checkout_root, lane_name, lane_namespace, port_free
from tools.preview_servers.recipes import Recipe, discover_recipes, trust_recipe, trusted_recipe_ids

READY_TIMEOUT_SECONDS = 60.0
_POLL_SECONDS = 0.4
_PORT_RETRIES = 3
_LOG_TAIL_CHARS = 4000


class ApprovalRequired(Exception):
    """The recipe has not been approved for this repository; the caller must show it and ask."""

    def __init__(self, recipe: Recipe):
        super().__init__(f"approve `{recipe.command}` in {recipe.cwd} first")
        self.recipe = recipe


@dataclass
class _Server:
    id: str
    checkout: str
    recipe: Recipe
    namespace: LaneNamespace
    process_id: str = ""
    state: str = "starting"
    error: str = ""
    generation: int = 0
    started_at: float = field(default_factory=time.time)


_lock = threading.Lock()
_servers: dict[str, dict[str, _Server]] = {}


def _registry():
    from terminal_backends.process_registry import process_registry
    return process_registry


def _live_ports(checkout: str, *, skip: str = "") -> frozenset[int]:
    return frozenset(s.namespace.port for s in _servers.get(checkout, {}).values()
                     if s.id != skip and s.state in ("starting", "ready"))


def _spawn(server: _Server, avoid: frozenset[int]) -> None:
    """Start *server*'s recipe on a free port of its lane and arm its readiness watch."""
    server.namespace = lane_namespace(server.checkout, key=server.recipe.id, avoid=avoid)
    # The user started it, not a turn: its own owner key, and no agent lifecycle sweep (session end,
    # turn timeout, agent close) stops it; an explicit kill still does.
    owner = f"preview-servers:{server.namespace.name}"
    session = _registry().spawn_local(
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


def _watch(server: _Server, generation: int) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        with _lock:
            if server.generation != generation or server.state != "starting":
                return
        proc = _registry().get(server.process_id)
        if proc is None or proc.exited:
            _exited_before_ready(server, generation, proc)
            return
        if _answers(server.namespace.url):
            with _lock:
                if server.generation == generation and server.state == "starting":
                    server.state = "ready"
            return
        time.sleep(_POLL_SECONDS)
    with _lock:
        if server.generation == generation and server.state == "starting":
            server.state, server.error = "failed", f"no answer on {server.namespace.url} after {int(READY_TIMEOUT_SECONDS)}s"


def _exited_before_ready(server: _Server, generation: int, proc) -> None:
    """Retry on the next port when another process took ours in the meantime, else report the exit."""
    code = getattr(proc, "exit_code", None)
    with _lock:
        if server.generation != generation or server.state != "starting":
            return
        taken = not port_free(server.namespace.port)
        if taken and generation < _PORT_RETRIES:
            _spawn(server, _live_ports(server.checkout, skip=server.id) | {server.namespace.port})
            return
        server.state = "failed"
        server.error = (f"port {server.namespace.port} is in use by another process" if taken
                        else f"exited with code {code}" if code is not None else "exited before it was ready")


def _find_recipe(checkout: str, recipe_id: str) -> Recipe:
    recipe = next((r for r in discover_recipes(checkout) if r.id == recipe_id), None)
    if recipe is None:
        raise ValueError(f"no launch command {recipe_id!r} in {checkout}")
    return recipe


def start_server(cwd: str, recipe_id: str, *, approve: bool = False) -> dict:
    """Start an approved recipe in *cwd*'s checkout (``approve`` records the user's approval first).
    A recipe already running there is returned, never started twice."""
    checkout = checkout_root(cwd)
    recipe = _find_recipe(checkout, recipe_id)
    if recipe.id not in trusted_recipe_ids():
        if not approve:
            raise ApprovalRequired(recipe)
        trust_recipe(checkout, recipe)
    with _lock:
        running = next((s for s in _servers.get(checkout, {}).values()
                        if s.recipe.id == recipe.id and s.state in ("starting", "ready")), None)
        if running is None:
            running = _Server(id=uuid.uuid4().hex[:10], checkout=checkout, recipe=recipe,
                              namespace=lane_namespace(checkout, key=recipe.id))
            _spawn(running, _live_ports(checkout))
            _servers.setdefault(checkout, {})[running.id] = running
        return _row(running)


def restart_server(cwd: str, server_id: str) -> dict:
    checkout = checkout_root(cwd)
    with _lock:
        server = _servers.get(checkout, {}).get(server_id)
        if server is None:
            raise ValueError(f"no server {server_id!r} in {checkout}")
        server.generation += 1  # retire the old watch before its process goes away
        _registry().kill_process(server.process_id, source="preview.servers.restart")
        _spawn(server, _live_ports(checkout, skip=server.id))
        return _row(server)


def stop_servers(cwd: str, server_id: str | None = None) -> int:
    """Stop this checkout's servers (one, or all): only processes this module started here."""
    checkout = checkout_root(cwd)
    with _lock:
        owned = _servers.get(checkout, {})
        targets = [owned[server_id]] if server_id in owned else [] if server_id else list(owned.values())
        for server in targets:
            server.generation += 1
            _registry().kill_process(server.process_id, source="preview.servers.stop")
            owned.pop(server.id, None)
    return len(targets)


def _row(server: _Server) -> dict:
    proc = _registry().get(server.process_id)
    exited = proc is None or proc.exited
    state = server.state if not (exited and server.state == "ready") else "failed"
    error = server.error or ("" if not exited or state != "failed"
                             else f"exited with code {getattr(proc, 'exit_code', None)}")
    return {
        "id": server.id, "recipe_id": server.recipe.id, "command": server.recipe.command, "cwd": server.recipe.cwd,
        "url": server.namespace.url, "port": server.namespace.port, "lane": server.namespace.name, "state": state,
        "error": error, "process_id": server.process_id,
        "exit_code": getattr(proc, "exit_code", None) if exited else None,
        "log_tail": ((proc.output_buffer or "") if proc is not None else "")[-_LOG_TAIL_CHARS:],
    }


def snapshot(cwd: str) -> dict:
    """The checkout's lane, its launch commands (approved or not) and the servers started here."""
    checkout = checkout_root(cwd)
    trusted = trusted_recipe_ids()
    recipes = [{"id": r.id, "command": r.command, "cwd": r.cwd, "source": r.source, "approved": r.id in trusted}
               for r in discover_recipes(checkout)]
    with _lock:
        servers = [_row(s) for s in _servers.get(checkout, {}).values()]
    return {"checkout": checkout, "lane": lane_name(checkout),
            "recipes": recipes, "servers": servers}
