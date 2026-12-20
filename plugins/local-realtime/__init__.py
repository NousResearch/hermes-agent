"""Opt-in, keyless Realtime speech over loopback on the gateway machine."""

import asyncio
from contextlib import asynccontextmanager

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosedOK

from agent.realtime_voice.provider import RealtimeVoiceProvider


class _LoopbackConnection(connect):
    def process_redirect(self, exc: Exception) -> Exception:
        # Neither a redirect nor a system proxy may take microphone audio off loopback.
        return exc


class LocalRealtime(RealtimeVoiceProvider):
    name = "local-realtime"

    def __init__(self, ctx):
        self._ctx = ctx

    def _port(self) -> int:
        value = str(self._ctx.get_config("port", 8765)).strip()
        return int(value) if value.isdecimal() and len(value) <= 5 else 0

    def is_available(self) -> bool:
        return 0 < self._port() <= 65535

    @asynccontextmanager
    async def open_session(self):
        port = await asyncio.to_thread(self._port)
        async with _LoopbackConnection(
            f"ws://127.0.0.1:{port}/v1/realtime",
            proxy=None, open_timeout=8, close_timeout=2, max_size=1 << 20,
        ) as ws:
            try:
                yield ws
            except ConnectionClosedOK:
                # The local server ended the call normally.
                return


def register(ctx):
    ctx.register_realtime_voice_provider(LocalRealtime(ctx))
