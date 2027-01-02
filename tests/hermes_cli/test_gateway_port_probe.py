"""Regression coverage for the Windows API listener restart probe."""

import socket
from contextlib import nullcontext

import pytest

from hermes_cli import gateway


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost", "0.0.0.0", "::"])
def test_windows_restart_waits_for_delayed_refusal(monkeypatch, host):
    """A closed Windows loopback port can take about two seconds to refuse a connect."""
    def delayed_refusal(address, timeout):
        if timeout < 2.0:
            raise TimeoutError
        raise ConnectionRefusedError

    monkeypatch.setattr(socket, "create_connection", delayed_refusal)
    assert gateway._wait_for_tcp_port_free(host, 8642, timeout=2.5)


@pytest.mark.parametrize("accepts", [True, False])
def test_connected_or_stalled_listener_is_busy(monkeypatch, accepts):
    def connect(address, timeout):
        if accepts:
            return nullcontext()
        raise TimeoutError

    monkeypatch.setattr(socket, "create_connection", connect)
    assert not gateway._wait_for_tcp_port_free("127.0.0.1", 8642, timeout=0)
