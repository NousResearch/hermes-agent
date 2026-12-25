"""The mark a ``tools/call`` gets when its connection was never made.

Separate from ``errors`` for the reason ``call_failures`` gives: a process that outlives ``hermes update`` keeps
the old ``errors`` in memory, and ``handlers`` importing a new name from it would fail every MCP call.
"""

# Value recorded among a call's HTTP statuses (``errors._TOOL_CALL_STATUSES``): no server can have acted on it.
RPC_NOT_SENT = 0
