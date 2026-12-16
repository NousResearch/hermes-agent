"""A request the gateway never answers reads as "Hermes is slow", never as the RPC method it timed out on.

Agents and people running `hermes` hit `Gateway did not answer session.create` while the local gateway was
wedged (load 15-47, 7-34 concurrent agents); the gateway usually answered moments later.
"""

import asyncio

import pytest

from hermes_cli.gateway_client import NO_REPLY, GatewayClientError
from hermes_cli.gateway_owner_restart import _transport_lost
from tests.hermes_cli.test_gateway_tools_notify import _connected


def test_an_unanswered_request_says_hermes_is_slow_without_naming_the_method():
    conn, client = _connected()
    real = client.rpc

    async def rpc(method, **params):
        if method == "session.create":
            await asyncio.Event().wait()  # the gateway never answers
        return await real(method, **params)

    client.rpc = rpc
    try:
        with pytest.raises(GatewayClientError) as raised:
            conn.call("session.create", timeout=0.2)
    finally:
        conn.close()
    assert str(raised.value) == NO_REPLY
    assert "session.create" not in str(raised.value)


def test_an_unanswered_request_is_still_waited_out_like_a_lost_transport():
    """An owner restart wait keeps treating a missed reply as transient, as it did for the old text."""
    assert _transport_lost(GatewayClientError(NO_REPLY))
