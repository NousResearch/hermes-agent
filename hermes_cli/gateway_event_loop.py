"""Run the gateway entry coroutine on uvloop when available, else asyncio."""

from __future__ import annotations


def run_gateway_coro(coro):
    try:
        import uvloop
        run = uvloop.run
    except (ImportError, AttributeError):
        import asyncio
        return asyncio.run(coro)
    return run(coro)
