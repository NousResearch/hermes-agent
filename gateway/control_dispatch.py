"""POSIX control workers, separated along the hosted producer's callback dependency, with cron fires
on their own pool."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from typing import Callable


class ControlRequestDispatcher:
    def __init__(self) -> None:
        self._controls = ThreadPoolExecutor(thread_name_prefix='gateway-control')
        self._by_verb = {
            # Producers synchronously call back into hosted-attest/identify on this listener,
            # then await session work which can itself need the loop's default executor.
            'hosted-producer': ThreadPoolExecutor(thread_name_prefix='gateway-hosted-producer'),
            # A cron fire can wait out a cold boot (gateway/cron_fire.py); a burst of them must
            # never hold the workers identify/session-ticket answer on.
            'cron-fire': ThreadPoolExecutor(thread_name_prefix='gateway-cron-fire'),
            'cron-run-now': ThreadPoolExecutor(thread_name_prefix='gateway-cron-run-now'),
        }

    async def dispatch(
        self, handler: Callable[[bytes, str | None], bytes], raw: bytes, peer: str | None,
    ) -> bytes:
        try:
            request = json.loads(raw)
        except (ValueError, RecursionError):
            request = None
        # Scheduling is not authorization: the handler still validates the full envelope
        # and authenticated peer before invoking either private operation.
        verb = request.get('verb') if isinstance(request, dict) else None
        executor = self._by_verb.get(verb, self._controls) if isinstance(verb, str) else self._controls
        return await asyncio.get_running_loop().run_in_executor(executor, handler, raw, peer)

    def close(self) -> None:
        # Never run queued mutations after listener shutdown. In-flight handlers retain
        # their existing RPC deadlines; waiting for them here could block the owner loop.
        for executor in (*self._by_verb.values(), self._controls):
            executor.shutdown(wait=False, cancel_futures=True)
