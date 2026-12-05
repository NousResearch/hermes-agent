"""A stream consumer must not keep writing to a disconnected adapter.

The gateway's reconnect path builds a NEW platform adapter and swaps it into
``self.adapters[platform]`` (see ``gateway/run.py`` reconnect loop), then calls
``disconnect()`` on the old one, which clears its transport handle. A turn
already in flight keeps its ``GatewayStreamConsumer`` alive, and before this
fix that consumer held the adapter object it was constructed with — so every
subsequent send went to a dead object and returned
``SendResult(success=False, error="Not connected")`` **without raising**. The
only trace was ``[stream-consumer] outbound commentary: N chars,
success=False, message_id=none``: the turn kept running, the user got nothing.

Measured live 2026-10-18: Discord forced a reconnect at 14:50:12 mid-turn; the
in-flight commentary send at 14:59:33 failed with no exception logged, and the
turn's answer was lost.

These tests pin both directions:

* RED control — with no resolver the consumer stays pinned to the dead
  adapter (the pre-fix behaviour, still reachable by construction).
* With a resolver the consumer follows the swap and its send lands on the
  live adapter.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig


def _make_adapter(*, dead: bool = False) -> MagicMock:
    adapter = MagicMock()
    adapter.REQUIRES_EDIT_FINALIZE = False
    adapter.MAX_MESSAGE_LENGTH = 4096
    if dead:
        # Exactly what plugins/platforms/discord/adapter.py::send returns when
        # ``self._client`` is None after disconnect().
        adapter.send = AsyncMock(
            return_value=SimpleNamespace(
                success=False, message_id=None, error="Not connected",
            )
        )
    else:
        adapter.send = AsyncMock(
            return_value=SimpleNamespace(
                success=True, message_id="live_1", error=None,
            )
        )
    adapter.edit_message = AsyncMock(
        return_value=SimpleNamespace(success=True, message_id="live_1")
    )
    return adapter


def _sent_texts(adapter) -> list[str]:
    return [c.kwargs.get("content", "") for c in adapter.send.call_args_list]


class TestAdapterRefresh:
    @pytest.mark.asyncio
    async def test_red_control_without_resolver_stays_on_dead_adapter(self):
        """No resolver → the consumer keeps the object it was built with.

        This is the failure the fix exists for. It must remain observable, so
        the green case below is not green by construction (R192).
        """
        dead = _make_adapter(dead=True)
        live = _make_adapter()
        consumer = GatewayStreamConsumer(
            dead, "chat_1",
            StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1),
        )

        # The gateway reconnects: a fresh adapter is now the registered one.
        assert consumer.adapter is dead

        delivered = await consumer._send_commentary("progress update")

        assert delivered is False
        assert _sent_texts(dead) == ["progress update"]
        assert _sent_texts(live) == []

    @pytest.mark.asyncio
    async def test_resolver_follows_adapter_swap_mid_turn(self):
        """With a resolver the consumer picks up the live adapter."""
        dead = _make_adapter(dead=True)
        live = _make_adapter()
        registry = {"current": dead}

        consumer = GatewayStreamConsumer(
            dead, "chat_1",
            StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1),
            adapter_resolver=lambda: registry["current"],
        )
        assert consumer.adapter is dead

        registry["current"] = live  # reconnect swaps the registry entry

        delivered = await consumer._send_commentary("progress update")

        assert delivered is True
        assert _sent_texts(live) == ["progress update"]
        assert _sent_texts(dead) == []
        assert consumer.adapter is live

    @pytest.mark.asyncio
    async def test_resolver_returning_none_falls_back_to_original(self):
        """A resolver that cannot resolve must not disable delivery."""
        primary = _make_adapter()
        consumer = GatewayStreamConsumer(
            primary, "chat_1",
            StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1),
            adapter_resolver=lambda: None,
        )

        assert consumer.adapter is primary
        assert await consumer._send_commentary("hello") is True
        assert _sent_texts(primary) == ["hello"]

    @pytest.mark.asyncio
    async def test_raising_resolver_never_breaks_delivery(self):
        """A broken resolver degrades to the original adapter, no exception."""
        primary = _make_adapter()

        def _boom():
            raise RuntimeError("registry unavailable")

        consumer = GatewayStreamConsumer(
            primary, "chat_1",
            StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1),
            adapter_resolver=_boom,
        )

        assert consumer.adapter is primary
        assert await consumer._send_commentary("still works") is True
        assert _sent_texts(primary) == ["still works"]
