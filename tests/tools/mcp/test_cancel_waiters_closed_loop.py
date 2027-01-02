"""Invariant: waiter cancellation survives an already-closed event loop.

During interpreter shutdown the loop can be gone while waiters are still
pending; Future.cancel() schedules delivery via loop.call_soon and raises
RuntimeError on a closed loop. _cancel_waiters must skip those instead of
blowing up the shutdown path.
"""

import asyncio

from tools.mcp.connection import MCPServerTask


def test_cancel_waiters_with_closed_loop():
    closed = asyncio.new_event_loop()
    try:
        fut = closed.create_future()
        # A waiter carries a done-callback: cancel() schedules it via call_soon,
        # which is where a closed loop raises RuntimeError.
        fut.add_done_callback(lambda _f: None)
    finally:
        closed.close()
    asyncio.run(MCPServerTask._cancel_waiters(fut))
