"""Stops the container of a stdio MCP server that was started with ``docker run`` / ``podman run`` (#138312).

The stdio child is only the ``run`` client. PID 1 of many images (a shell script, a program without a SIGTERM
handler) ignores SIGTERM, so the final SIGKILL ends that client alone and the container stays. Each connection's
container carries a label of its own, and only a container with that label is ever signalled: never one of another
Hermes, of another connection, or of the user. The runtime removes a ``--rm`` container once it has ended; one
without ``--rm`` stays listed, as it does when a server exits by itself.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
import uuid

logger = logging.getLogger("tools.mcp.client")

_LABEL = "hermes-mcp-connection"
# Global options that take their value as the next argument. One missing here makes the command
# unrecognised, which leaves the server alone.
_GLOBAL_VALUE_FLAGS = frozenset({
    "--config", "--context", "-c", "--host", "-H", "--log-level", "-l", "--tlscacert", "--tlscert", "--tlskey",
    "--connection", "--url", "--identity", "--root", "--runroot", "--storage-driver", "--cgroup-manager"})
# What the MCP SDK gives any local server: this long to exit once stdin closes, then this long after SIGTERM.
_EOF_GRACE = _TERM_GRACE = 2.0
_CLI_TIMEOUT = 5.0
_stopping: set[ConnectionContainer] = set()


def stop_now(timeout: float = 3.0) -> None:
    """Before a hard exit, which waits for no thread: end the containers still in their grace period."""
    deadline = time.monotonic() + timeout
    for container in tuple(_stopping):
        container.hurry()
    for container in tuple(_stopping):
        container.join(max(0.0, deadline - time.monotonic()))


def _run_index(command: str, args: list) -> int | None:
    """Index of ``run`` in a ``docker|podman [global options] [container] run ...`` command, else None."""
    if os.path.basename(command).lower().removesuffix(".exe") not in ("docker", "podman"):
        return None
    i = 0
    while i < len(args) and str(args[i]).startswith("-"):
        i += 2 if args[i] in _GLOBAL_VALUE_FLAGS else 1
    if args[i:i + 1] == ["container"]:
        i += 1
    return i if args[i:i + 1] == ["run"] else None


class ConnectionContainer:
    """The container one connection starts. Its stop runs on a thread of its own, so it finishes when a connect
    times out or the MCP loop is torn down around it, and Python waits for it before the process exits."""

    def __init__(self, server_name: str, command: str, args: list, run: int, env: dict | None, cwd: str | None):
        self.label = f"{_LABEL}={uuid.uuid4().hex}"
        self.args = [*args[:run + 1], "--label", self.label, *args[run + 1:]]
        self._server_name, self._env, self._cwd = server_name, env, cwd
        # The user's global options, environment and directory: the daemon the container was started on.
        self._cli = [command, *(args[:run - 1] if args[run - 1:run] == ["container"] else args[:run])]
        self._client_gone, self._no_grace = threading.Event(), False
        self._stopper = threading.Thread(target=self._stop, name="mcp-container-stop", daemon=False)

    @classmethod
    def of(cls, server_name: str, command: str, args: list, env: dict | None, cwd: str | None) -> ConnectionContainer | None:
        run = _run_index(command, args) if isinstance(args, list) else None
        return None if run is None else cls(server_name, command, args, run, env, cwd)

    def begin_stop(self) -> None:
        """The session is over and the SDK is about to close stdin."""
        if self._stopper.ident is None:
            _stopping.add(self)
            self._stopper.start()

    def hurry(self) -> None:
        self._no_grace = True
        self._client_gone.set()

    def join(self, timeout: float | None = None) -> None:
        self._stopper.join(timeout)

    def finish_stop(self) -> None:
        """The ``run`` client is gone, or never started: wait until its container is too."""
        self._client_gone.set()
        self.begin_stop()
        self.join()

    def _stop(self) -> None:
        try:
            self._stop_container()
        finally:
            _stopping.discard(self)

    def _stop_container(self) -> None:
        self._client_gone.wait(_EOF_GRACE)
        deadline = asked = None
        while found := self._containers():
            running = [cid for cid, state in found if state != "created"]  # created: the daemon may still start it
            deadline = deadline or time.monotonic() + _TERM_GRACE
            if self._no_grace or time.monotonic() >= deadline:
                if running:
                    killed = self._run("kill", *running) is not None or not self._containers()
                    logger.log(logging.INFO if killed else logging.WARNING, "MCP server '%s': container %s %s",
                               self._server_name, ", ".join(running), "stopped" if killed else "could not be stopped")
                return
            if running and not asked:
                asked = self._run("kill", "--signal", "TERM", *running) or True
            time.sleep(0.2)

    def _containers(self) -> list[tuple[str, str]]:
        """``(id, state)`` of this connection's container unless it has ended."""
        rows = (row.split() for row in (self._run(
            "ps", "--all", "--filter", f"label={self.label}", "--format", "{{.ID}} {{.State}}") or "").splitlines())
        return [(row[0], row[1].lower()) for row in rows
                if len(row) > 1 and row[1].lower() not in ("exited", "dead", "removing", "stopped")]

    def _run(self, *args: str) -> str | None:
        """Output of one bounded CLI call; None when it failed. Cleanup never fails the connection."""
        try:
            done = subprocess.run([*self._cli, *args], check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  stdin=subprocess.DEVNULL, timeout=_CLI_TIMEOUT, env=self._env, cwd=self._cwd)
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.warning("MCP server '%s': %s %s failed: %s", self._server_name, self._cli[0], args[0], exc)
            return None
        if done.returncode != 0:
            logger.debug("MCP server '%s': %s %s: %s", self._server_name, self._cli[0], args[0], done.stderr.strip())
            return None
        return done.stdout
