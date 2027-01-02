"""The MCP extensions Hermes declares to a server, merged into one set of ``ClientSession`` kwargs.

An extension module owns its id, its config switch and a ``session_kwargs(config)`` returning ``{}`` when it is
off, else the SDK's kwargs keyed by extension id (``{"extensions": {ID: settings}, "result_claims": {ID: [claim]}}``).
A new extension is one more entry in ``_DECLARED``. The SDK advertises them on modern (2026-07-28+) wires only.
"""

from typing import Any

from tools.mcp import tasks

_DECLARED = (tasks.session_kwargs,)


def session_kwargs(config: dict | None) -> dict[str, Any]:
    merged: dict[str, dict] = {}
    for declare in _DECLARED:
        for kwarg, by_extension in declare(config).items():
            merged.setdefault(kwarg, {}).update(by_extension)
    return merged
