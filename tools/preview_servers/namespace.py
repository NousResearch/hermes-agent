"""A checkout's local service namespace: lane name, loopback port and the env its servers get."""

from __future__ import annotations

import hashlib
import os
import re
import socket
from dataclasses import dataclass
from pathlib import Path

from hermes_cli._subprocess_compat import harden_git_argv, noninteractive_git_env
from utils.git import run_git

# Preferred ports live in one block so a lane's URL stays the same across restarts while two
# checkouts almost never share a preference; a taken port moves to the next one in the block.
PORT_BLOCK_START = 41000
PORT_BLOCK_SIZE = 2000
PORT_ATTEMPTS = 40
LOOPBACK_HOST = "127.0.0.1"


@dataclass(frozen=True)
class LaneNamespace:
    """What one checkout's servers are told about themselves (all non-secret)."""

    checkout: str
    name: str
    port: int

    @property
    def url(self) -> str:
        return f"http://{LOOPBACK_HOST}:{self.port}"

    @property
    def db_suffix(self) -> str:
        """A database-name suffix that stays apart from other lanes' (``app_db`` + ``_<suffix>``)."""
        return self.name.replace("-", "_")

    def env(self) -> dict[str, str]:
        return {"PORT": str(self.port), "HERMES_LANE_NAME": self.name, "HERMES_LANE_URL": self.url,
                "HERMES_LANE_DB_SUFFIX": self.db_suffix}


def checkout_root(path: str) -> str:
    """The git work tree *path* is in (a linked worktree is its own checkout), else *path* itself."""
    folder = os.path.realpath(os.path.expanduser(path))
    if not os.path.isdir(folder):
        raise ValueError(f"not a folder: {path}")
    result = run_git(harden_git_argv(["rev-parse", "--show-toplevel"]), cwd=folder, env=noninteractive_git_env(),
                     timeout=10)
    top = result.stdout.strip() if result.returncode == 0 else ""
    return os.path.realpath(top) if top else folder


def _digest(checkout: str) -> str:
    return hashlib.sha256(checkout.encode("utf-8")).hexdigest()


def lane_name(checkout: str) -> str:
    """``<folder>-<6 hex>``: readable, and distinct for two checkouts with the same folder name."""
    base = re.sub(r"[^a-z0-9]+", "-", Path(checkout).name.lower()).strip("-")[:24] or "lane"
    return f"{base}-{_digest(checkout)[:6]}"


def preferred_port(checkout: str, key: str = "") -> int:
    """Stable per (checkout, server): a lane's frontend and backend each keep their own port."""
    return PORT_BLOCK_START + int(_digest(f"{checkout}\0{key}")[:8], 16) % PORT_BLOCK_SIZE


def port_free(port: int) -> bool:
    """True when nothing listens on loopback *port* (a bind probe; the server binds it next)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name != "nt":
            # Bind the way dev servers do: closed connections still in TIME_WAIT (a restarted server's
            # last browser requests) leave the port usable. On Windows this flag would allow stealing
            # a live listener's port, and TIME_WAIT does not block a bind there anyway.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((LOOPBACK_HOST, port))
        except OSError:
            return False
    return True


def lane_namespace(checkout: str, *, key: str = "", avoid: frozenset[int] = frozenset(),
                   keep: int | None = None) -> LaneNamespace:
    """The checkout's namespace for server *key*: on *keep* (the port a restarted server already uses,
    so its address does not move) while that is free, else on the first free port at or after its
    preferred one."""
    if keep is not None and keep not in avoid and port_free(keep):
        return LaneNamespace(checkout=checkout, name=lane_name(checkout), port=keep)
    start = preferred_port(checkout, key)
    for step in range(PORT_ATTEMPTS):
        port = PORT_BLOCK_START + (start - PORT_BLOCK_START + step) % PORT_BLOCK_SIZE
        if port not in avoid and port_free(port):
            return LaneNamespace(checkout=checkout, name=lane_name(checkout), port=port)
    raise RuntimeError(f"no free port in {PORT_ATTEMPTS} tries from {start}")
