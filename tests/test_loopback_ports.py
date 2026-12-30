"""``tests.loopback_ports.listen_port``: a port a server binds later, outside the ephemeral range."""
import socket
from pathlib import Path

from tests.loopback_ports import listen_port


def _with_ephemeral_range(monkeypatch, text):
    monkeypatch.setattr(Path, "read_text", lambda self, encoding=None: text)


def _bindable(port):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))


def test_port_is_picked_below_the_ephemeral_range(monkeypatch):
    _with_ephemeral_range(monkeypatch, "32768 60999\n")
    port = listen_port()
    assert 20768 <= port < 32768
    _bindable(port)


def test_a_range_starting_at_1024_still_yields_a_bindable_port(monkeypatch):
    """Some containers hand out ``1024 65535``: no unprivileged port lies below it."""
    _with_ephemeral_range(monkeypatch, "1024 65535\n")
    port = listen_port()
    assert port >= 1024
    _bindable(port)
