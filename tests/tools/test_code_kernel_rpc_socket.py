"""execute_code's tool-RPC listener on a mount that cannot keep a socket private (#118531)."""

import errno
import os
import shutil
import socket
import stat
import tempfile

import pytest

import hermes_constants
from tools import code_kernel


@pytest.fixture(params=["bind-refused", "chmod-refused", "chmod-ignored"])
def shared_mount(request, monkeypatch):
    """A socket dir where bind() fails, or where chmod on a socket fails or does nothing.

    Everywhere else both are real."""
    mount = tempfile.mkdtemp(prefix="hk_", dir="/tmp")  # no-tmp: ok — short AF_UNIX path
    real_chmod = os.chmod

    class MountSocket(socket.socket):
        def bind(self, address):
            if request.param == "bind-refused" and os.path.dirname(address) == mount:
                raise OSError(errno.EINVAL, "Invalid argument")
            super().bind(address)

    def mount_chmod(path, mode, *args, **kwargs):
        if os.path.dirname(os.path.abspath(str(path))) != mount:
            return real_chmod(path, mode, *args, **kwargs)
        real_chmod(path, 0o755)
        if request.param == "chmod-refused":
            raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(socket, "socket", MountSocket)
    monkeypatch.setattr(os, "chmod", mount_chmod)
    monkeypatch.setattr(hermes_constants, "socket_safe_tmpdir", lambda: mount)
    yield mount
    shutil.rmtree(mount, ignore_errors=True)


@pytest.mark.skipif(os.name != "posix", reason="POSIX AF_UNIX listener")
def test_rpc_listener_moves_to_a_filesystem_that_keeps_it_private(shared_mount):
    kernel = code_kernel.SessionKernel(("owner", "session"))
    try:
        endpoint = code_kernel._bind_rpc_socket(kernel)

        assert endpoint == kernel.sock_path
        assert os.path.dirname(endpoint) != shared_mount
        assert stat.S_IMODE(os.lstat(endpoint).st_mode) & 0o077 == 0
        assert os.listdir(shared_mount) == []
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(endpoint)
    finally:
        if kernel.server_sock is not None:
            kernel.server_sock.close()
        if kernel.sock_path and os.path.exists(kernel.sock_path):
            os.unlink(kernel.sock_path)
