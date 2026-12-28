"""The gateway's SSH path without ControlMaster (Windows), against a real sshd."""
import getpass
import http.server
import shutil
import subprocess
import threading
import urllib.request

import pytest

from hermes_cli.gateway_connections_ssh_nomux import NoMuxSshConnection
from hermes_cli.gateway_connections_ssh_transport import SshEndpoint, SshReachError, pick_local_port
from tests.loopback_ports import listen_port
from tests.waiting import wait_until

pytestmark = [pytest.mark.platforms("posix"), pytest.mark.live_system_guard_bypass]
SSHD = shutil.which("sshd") or shutil.which("sshd", path="/usr/sbin")


@pytest.fixture
def ssh(tmp_path):
    client = shutil.which("ssh")
    if not (SSHD and client):
        pytest.skip("OpenSSH is not installed")
    for name in ("host", "user"):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", tmp_path / name], check=True)
    port = listen_port()
    (tmp_path / "sshd").write_text(
        f"Port {port}\nListenAddress 127.0.0.1\nHostKey {tmp_path}/host\nAuthorizedKeysFile {tmp_path}/user.pub\n"
        "PidFile none\nStrictModes no\nUsePAM no\n")
    # ssh reads the account's own ~/.ssh whatever HOME says: a config file keeps the test out of it.
    (tmp_path / "config").write_text(f"UserKnownHostsFile {tmp_path}/known\nIdentityAgent none\n")
    wrapper = tmp_path / "ssh"
    wrapper.write_text(f'#!/bin/sh\nexec {client} -F {tmp_path}/config "$@"\n')
    wrapper.chmod(0o755)
    server = subprocess.Popen([SSHD, "-D", "-e", "-f", tmp_path / "sshd"], stderr=subprocess.DEVNULL)
    connection = NoMuxSshConnection(
        SshEndpoint("127.0.0.1", getpass.getuser(), port, str(tmp_path / "user")), ssh_binary=str(wrapper))
    try:
        wait_until(lambda: connection.is_alive(), timeout=20, what="sshd")
        yield connection
    finally:
        connection.close()
        server.terminate()
        server.wait(10)


def test_commands_and_a_tunnel_work_without_a_shared_master(ssh):
    class Page(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"through the tunnel")

        def log_message(self, *args):
            pass
    ssh.open()
    assert ssh.exec("cat", stdin_data="typed") == "typed"
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Page) as remote:
        threading.Thread(target=remote.serve_forever, daemon=True).start()
        local, target = pick_local_port(), remote.server_address[1]
        ssh.forward(local, target)
        with urllib.request.urlopen(f"http://127.0.0.1:{local}/", timeout=10) as answer:
            assert answer.read() == b"through the tunnel"

        # A tunnel whose child died is not alive, which is what makes ensure_tunnel open it again.
        (child,) = ssh._children.values()
        child.kill()
        child.wait(10)
        assert not ssh.is_alive()
        ssh.cancel_forward(local, target)
        ssh.forward(local, target)
        (child,) = ssh._children.values()
        assert ssh.is_alive()
        ssh.close()
        assert child.poll() is not None
        remote.shutdown()


def test_a_taken_local_port_is_refused_not_mistaken_for_the_tunnel(ssh):
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler) as other:
        with pytest.raises(SshReachError):
            ssh.forward(other.server_address[1], 9)
    assert not ssh._children
