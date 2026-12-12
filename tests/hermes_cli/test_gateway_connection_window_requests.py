"""A terminal chat answers a window's server request (a plugin's desktop half, a preview read) with a
decline at once, idle or mid-turn, so the gateway passes it on instead of waiting out its deadline."""
import json
import queue

import pytest

from hermes_cli.gateway_connection import GatewayConnection
from tests.hermes_cli.test_gateway_connection_reconnect import Gateway
from tests.waiting import wait_until


@pytest.fixture
def conn():
    connection = GatewayConnection(connect=Gateway().dial)
    connection.start(5)
    yield connection
    connection.close()


def test_an_idle_terminal_declines_a_window_request_and_keeps_its_own_prompts(conn):
    life = conn._live[0]
    sent = []

    async def send(text):
        sent.append(json.loads(text))

    life.websocket = type("Socket", (), {"send": staticmethod(send)})()

    def deliver(frame):
        conn.loop.call_soon_threadsafe(life.events.put_nowait, frame)

    deliver({"jsonrpc": "2.0", "id": "srq-w", "method": "plugin.request",
             "params": {"session_id": "s", "plugin": "p", "name": "n", "payload": None}})
    wait_until(lambda: sent, timeout=5)
    assert sent == [{"jsonrpc": "2.0", "id": "srq-w",
                     "error": {"code": -32601, "message": "a terminal does not answer plugin.request"}}]

    sudo = {"jsonrpc": "2.0", "id": "srq-s", "method": "sudo", "params": {"session_id": "s"}}
    deliver(sudo)
    queued = []

    def drained():
        try:
            queued.append(conn.events.get_nowait())
        except queue.Empty:
            pass
        return any(isinstance(f, dict) and f.get("id") == "srq-s" for f in queued)

    wait_until(drained, timeout=5)
    assert len(sent) == 1  # its own prompt waits for the turn that answers it
