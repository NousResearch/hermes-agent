"""An OS-assigned gateway port must be one the Desktop renderer is allowed to dial.

Chromium refuses to dial its "restricted" ports from a renderer (``net::ERR_UNSAFE_PORT``: IRC and
friends, plus 10080). The Desktop window is a renderer; the gateway's main process is Node and is
unaffected, so a draw that lands on one of those ports yields a gateway that reports READY over a
window that can never open a WebSocket to it. The dynamic port range only reaches them on a host
whose range was lowered (``netsh int ipv4 show dynamicport tcp`` showing 1024-15000 rather than
49152-65535), which makes a blocked draw rare but not impossible (~0.2% of draws on such a host).
"""
import logging
import socket

import gateway.run_api as run_api


class _FakeListener:
    """The socket ``_listen_socket`` would return, reporting one scripted port."""

    def __init__(self, port):
        self.port = port
        self.closed = False
        self.bound = None

    def bind(self, address):
        self.bound = address

    def getsockname(self):
        return ("127.0.0.1", self.port)

    def close(self):
        self.closed = True


def _scripted_draws(monkeypatch, ports):
    """Make every ephemeral draw report the next port in *ports*."""
    scripted = iter(ports)
    made = []

    def fake_listener_socket(family, kind, proto, port, *, dual_stack=False):
        listener = _FakeListener(next(scripted))
        made.append(listener)
        return listener

    monkeypatch.setattr(run_api, "_listener_socket", fake_listener_socket)
    return made


def _draw():
    return run_api._bind_dialable_ephemeral(
        family=socket.AF_INET, kind=socket.SOCK_STREAM, proto=0,
        address=("127.0.0.1", 0), companion=None, dual_stack=False)


def test_a_blocked_draw_is_discarded_and_redrawn(monkeypatch):
    made = _scripted_draws(monkeypatch, [6666, 6667, 49152])

    listener = _draw()

    assert listener.getsockname()[1] == 49152
    assert [entry.closed for entry in made] == [True, True, False]


def test_a_dialable_draw_is_used_as_drawn(monkeypatch):
    made = _scripted_draws(monkeypatch, [49152])

    listener = _draw()

    assert listener.getsockname()[1] == 49152
    assert [entry.closed for entry in made] == [False]


def test_every_draw_blocked_still_starts_on_the_last_one(monkeypatch, caplog):
    blocked = 6666
    made = _scripted_draws(monkeypatch, [blocked] * run_api._EPHEMERAL_PORT_ATTEMPTS)

    with caplog.at_level(logging.WARNING):
        listener = _draw()

    assert listener.getsockname()[1] == blocked
    assert len(made) == run_api._EPHEMERAL_PORT_ATTEMPTS
    assert made[-1].closed is False
    assert all(entry.closed for entry in made[:-1])
    assert "blocked by Chromium" in caplog.text


def test_chromium_restricted_ports_are_all_covered():
    """The set the guard consults is Chromium's ``kRestrictedPorts``."""
    assert {6665, 6666, 6667, 6668, 6669, 6679, 6697, 10080, 6000} <= run_api._CHROMIUM_UNSAFE_PORTS
    # The Windows default dynamic range starts above every restricted port, so restoring a lowered
    # range removes the failure mode entirely; the guard covers hosts where it is still lowered.
    assert max(run_api._CHROMIUM_UNSAFE_PORTS) < 49152
