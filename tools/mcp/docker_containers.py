"""Container hygiene for stdio MCP servers started with ``docker run`` / ``podman run`` (#138312).

The stdio child is only the ``run`` client. Its container outlives it when Hermes dies hard, and also
on an ordinary stop: PID 1 of many images (a shell script, a program without a SIGTERM handler)
ignores SIGTERM, so the final SIGKILL ends the client alone. ``--init`` would fix the signal but
breaks images that must own PID 1 (s6-overlay), so containers are found again by label instead:

* ``hermes-mcp-connection`` is unique per connection; its container is killed when the connection ends;
* ``hermes-mcp-owner`` names the Hermes process; before a connect, the same server's containers whose
  owner is provably dead are killed.

Killing is enough: the runtime itself removes a ``--rm`` container, and one without ``--rm`` is the
user's to keep. A container without these labels was not started by Hermes and is never touched.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import logging
import os
import platform
import re
import subprocess
import time
import uuid
from dataclasses import dataclass, field

import psutil

from hermes_cli.process_identity import _live_boot_id, _pid_alive_matches, worker_birth

logger = logging.getLogger("tools.mcp.client")

_SERVER_LABEL = "hermes-mcp-server"
_OWNER_LABEL = "hermes-mcp-owner"
_CONNECTION_LABEL = "hermes-mcp-connection"
_USER_LABEL_RE = re.compile(rf"(?:--label=|-l=?)?(?:{_SERVER_LABEL}|{_OWNER_LABEL}|{_CONNECTION_LABEL})=")
# Global options that take their value as the next argument. One missing here makes the argv
# unrecognised, which leaves the server alone.
_GLOBAL_VALUE_FLAGS = frozenset({
    "--config", "--context", "-c", "--host", "-H", "--log-level", "-l", "--tlscacert", "--tlscert", "--tlskey",
    "--connection", "--url", "--identity", "--root", "--runroot", "--storage-driver", "--cgroup-manager"})
# Per call, so a hung daemon cannot hold a stop or a connect.
_CLI_TIMEOUT = 5.0
# A closing connection's server gets this long to exit on stdin EOF, then this long on SIGTERM. The SDK
# waits 2s for each and then kills only the client: too slow for a gateway that closes its profiles one
# after another inside 5s.
_EOF_GRACE = 1.0
_TERM_GRACE = 0.5


@functools.lru_cache(maxsize=1)
def _pid_scope() -> str:
    """Where a PID means the same process: this machine, boot and PID namespace. A shared or remote
    daemon also shows containers of Hermes processes elsewhere, whose PIDs prove nothing here."""
    try:
        namespace = os.readlink("/proc/self/ns/pid")
    except OSError:
        namespace = ""
    return hashlib.sha256(f"{platform.node()}|{_live_boot_id()}|{namespace}".encode()).hexdigest()[:12]


def _owner_is_dead(owner: str) -> bool:
    """Only positive proof counts: a malformed or foreign label, or an unreadable process, is not."""
    try:
        pid, birth, scope = owner.split(":")
        return scope == _pid_scope() and _pid_alive_matches(int(pid), float(birth), boot=float(birth)) is False
    except ValueError:
        return False


def _run_index(command: str, args: list) -> int | None:
    """Index of ``run`` in a ``docker|podman [global options] [container] run ...`` argv, else None."""
    if os.path.basename(command).lower().removesuffix(".exe") not in ("docker", "podman"):
        return None
    i = 0
    while i < len(args) and str(args[i]).startswith("-"):
        i += 2 if args[i] in _GLOBAL_VALUE_FLAGS else 1
    if args[i:i + 1] == ["container"]:
        i += 1
    return i if args[i:i + 1] == ["run"] else None


@dataclass(frozen=True)
class DockerRunServer:
    """One connection's ``docker run`` server. ``cli`` keeps the user's global options and ``env``
    their DOCKER_HOST, so cleanup asks the daemon the container was started on."""

    server_name: str
    cli: list[str]
    env: dict[str, str]
    connection: str = field(default_factory=lambda: uuid.uuid4().hex)

    @classmethod
    def from_argv(cls, server_name: str, command: str, args: list, env: dict) -> tuple[DockerRunServer | None, list]:
        """``(server, labelled args)``; ``(None, args)`` for any other command, and for a user who
        sets these labels and so manages the containers."""
        run = _run_index(command, args or [])
        if run is None or any(_USER_LABEL_RE.match(str(a)) for a in args):
            return None, args
        global_options = args[:run - 1] if args[run - 1:run] == ["container"] else args[:run]
        server = cls(server_name, [command, *global_options], env)
        owner = f"{os.getpid()}:{worker_birth(psutil.Process()):.3f}:{_pid_scope()}"
        labels = [server._name_label, f"{_OWNER_LABEL}={owner}", f"{_CONNECTION_LABEL}={server.connection}"]
        return server, [*args[:run + 1], *(part for label in labels for part in ("--label", label)), *args[run + 1:]]

    @property
    def _name_label(self) -> str:
        return f"{_SERVER_LABEL}={re.sub(r'[^A-Za-z0-9_.-]', '_', self.server_name)[:63]}"

    def _query(self, *args: str) -> list[str]:
        """Output lines of one bounded CLI call; ``[]`` when it cannot run. Best effort: cleanup must
        never fail the connection."""
        from terminal_backends.remote_common import run_capture  # health: allow PLC0415 -- docker servers only
        try:
            result = run_capture([*self.cli, *args], timeout=_CLI_TIMEOUT, env=self.env)
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.warning("MCP server '%s': could not stop its container: %s", self.server_name, exc)
            return []
        if result.returncode != 0:
            logger.debug("MCP server '%s': docker %s: %s", self.server_name, args[0], result.stderr.strip())
        return result.stdout.splitlines()

    def _running(self, label: str) -> list[str]:
        return self._query("ps", "--filter", f"label={label}", "--format", "{{.ID}}")

    def _kill(self, ids: list[str], why: str) -> None:
        if ids:
            self._query("kill", *ids)
            logger.info("MCP server '%s': stopped container %s (%s)", self.server_name, ", ".join(ids), why)

    async def stop_after_grace(self) -> None:
        """Runs beside the SDK's client teardown, which closes stdin first and ends once the container
        does; cancelled when the server exits by itself."""
        await asyncio.sleep(_EOF_GRACE)
        await asyncio.to_thread(self.stop_container)

    def stop_container(self) -> None:
        """Stop this connection's container, if the server did not exit on its own."""
        label = f"{_CONNECTION_LABEL}={self.connection}"
        ids = self._running(label)
        if ids:
            self._query("kill", "--signal", "TERM", *ids)
            time.sleep(_TERM_GRACE)
            self._kill(self._running(label), "connection closed")

    def stop_dead_owners(self) -> None:
        """Stop this server's containers left running by Hermes processes that no longer exist."""
        ids = self._running(self._name_label)
        if not ids:
            return
        rows = self._query("inspect", "--format", f'{{{{.Id}}}} {{{{index .Config.Labels "{_OWNER_LABEL}"}}}}', *ids)
        pairs = [row.partition(" ")[::2] for row in rows]
        self._kill([cid for cid, owner in pairs if _owner_is_dead(owner)], "its Hermes process is gone")
