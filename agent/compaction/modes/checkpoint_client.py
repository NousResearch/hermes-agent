"""Sending a checkpoint request in the background, on a connection of its own.

Loaded at call time: a process updated in place may hold an older copy of every module that existed before this one.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from agent.compaction.modes.native import CheckpointRequest


def send_background(request: CheckpointRequest) -> Optional[list[dict[str, Any]]]:
    """``request.send()`` that outlives the agent: retirement shuts down in-flight sockets on the shared client,
    even while a stream is reading."""
    from openai import OpenAI

    from agent.process_bootstrap import build_keepalive_http_client
    from agent.ssl_verify import resolve_httpx_verify

    if not isinstance(request.client, OpenAI):
        return request.send()
    url = str(request.client.base_url)
    transport = build_keepalive_http_client(url, verify=resolve_httpx_verify(base_url=url))
    if transport is None:
        return request.send()
    with request.client.copy(http_client=transport) as client:
        return replace(request, client=client).send()
