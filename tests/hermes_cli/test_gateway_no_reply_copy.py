"""A request the gateway never answers reads as "Hermes is slow", never as the RPC method it timed out on."""

import asyncio
import logging

import pytest

from hermes_cli.gateway_client import NO_ANSWER, GatewayClientError
from hermes_cli.gateway_owner_restart import _transport_lost
from tests.hermes_cli.test_gateway_tools_notify import _connected


def test_an_unanswered_request_says_hermes_is_slow_and_logs_the_method(caplog):
    conn, client = _connected()
    real = client.rpc

    async def rpc(method, **params):
        if method == "session.create":
            await asyncio.Event().wait()  # the gateway never answers
        return await real(method, **params)

    client.rpc = rpc
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.gateway_connection"), \
                pytest.raises(GatewayClientError) as raised:
            conn.call("session.create", timeout=0.2)
    finally:
        conn.close()
    assert str(raised.value) == NO_ANSWER
    assert any("session.create" in record.getMessage() for record in caplog.records)


def test_an_unanswered_request_is_still_waited_out_like_a_lost_transport():
    """An owner restart wait treats a missed reply as transient."""
    assert _transport_lost(GatewayClientError(NO_ANSWER))
