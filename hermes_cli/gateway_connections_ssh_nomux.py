"""Gateway SSH connections where OpenSSH has no ControlMaster (Windows).

Mirrors the no-mux branch of Desktop's ``apps/desktop/electron/ssh-connection.ts``: every remote command
is its own ``ssh``, and each forward is one ``ssh -N -L`` child that lives as long as the tunnel.
"""

from __future__ import annotations

import socket
import subprocess
import tempfile
import time

from hermes_cli.gateway_connections_ssh_transport import (
    SshConnection, SshReachError, SshResult, base_ssh_options, build_exec_args, forward_spec, host_args)

_STOP_TIMEOUT_S = 5.0


def _accepts(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


class NoMuxSshConnection(SshConnection):
    """:class:`SshConnection` without a shared master; the endpoint carries no control path."""

    requires_control_path = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._children: dict[str, subprocess.Popen] = {}

    def open(self) -> None:
        self.exec("exit 0", timeout_s=self._connect_timeout_s)
        self._opened = True

    def is_alive(self) -> bool:
        if self._children:
            return all(child.poll() is None for child in self._children.values())
        return self._run_ok(build_exec_args(self.endpoint, "exit 0", self._connect_timeout_s), self._connect_timeout_s)

    def forward(self, local_port: int, remote_port: int, remote_host: str = "127.0.0.1") -> None:
        spec = forward_spec(local_port, remote_port, remote_host)
        self._log(f"forwarding 127.0.0.1:{local_port} -> {remote_host}:{remote_port}")
        if _accepts(local_port):  # another process took it: its answers are not the tunnel's
            raise SshReachError("unknown", f"Local port {local_port} is already in use.")
        # A file, not a pipe: nobody reads the child's stderr while it lives.
        with tempfile.TemporaryFile() as stderr:
            child = subprocess.Popen(
                [self.ssh_binary, "-N", "-L", spec, *base_ssh_options("", self._connect_timeout_s),
                 *host_args(self.endpoint), "--", self.endpoint.target],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=stderr,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            deadline = time.monotonic() + self._forward_timeout_s
            while child.poll() is None and time.monotonic() < deadline:
                # Checked again after the port answers: another process's listener is not this tunnel.
                if _accepts(local_port) and child.poll() is None:
                    self._children[spec] = child
                    return
                time.sleep(0.1)
            exited = child.poll()
            self._stop(child)
            stderr.seek(0)
            detail = stderr.read().decode(errors="replace")
        if exited is None:
            raise SshReachError("timeout", f"The SSH tunnel to {self.endpoint.target} did not open in time.")
        raise self._fail(SshResult(exited, "", detail), "unreachable")

    @staticmethod
    def _stop(child: subprocess.Popen) -> None:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(_STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(_STOP_TIMEOUT_S)

    def cancel_forward(self, local_port: int, remote_port: int, remote_host: str = "127.0.0.1") -> None:
        if (child := self._children.pop(forward_spec(local_port, remote_port, remote_host), None)) is not None:
            self._stop(child)

    def close(self) -> None:
        self._opened = False
        while self._children:
            self._stop(self._children.popitem()[1])
