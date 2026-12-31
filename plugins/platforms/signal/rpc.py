"""signal-cli JSON-RPC POST with a bounded response read, shared by the adapter and the standalone sender."""

import json
from typing import Any

from gateway.platforms.base import read_httpx_body_with_limit

SIGNAL_MAX_ATTACHMENT_SIZE = 100 * 1024 * 1024  # 100 MB
RPC_RESPONSE_MAX_BYTES = 16 * 1024 * 1024
# getAttachment returns the file as base64 (4 bytes per 3) inside the JSON-RPC envelope.
RPC_ATTACHMENT_RESPONSE_MAX_BYTES = 4 * ((SIGNAL_MAX_ATTACHMENT_SIZE + 2) // 3) + 64 * 1024


async def post_rpc(client: Any, http_url: str, payload: dict[str, Any], timeout: float) -> Any:
    """POST one JSON-RPC request and return the decoded response. Raises ``ValueError`` as soon as the
    body passes its limit, so an endless or oversized response is never held in memory."""
    limit = RPC_ATTACHMENT_RESPONSE_MAX_BYTES if payload["method"] == "getAttachment" else RPC_RESPONSE_MAX_BYTES
    async with client.stream("POST", f"{http_url}/api/v1/rpc", json=payload, timeout=timeout) as resp:
        resp.raise_for_status()
        return json.loads(await read_httpx_body_with_limit(resp, media_type="Signal RPC", max_bytes=limit))
