"""The MCP Events replay cursor follows admission: the server resumes after it, so it never passes an event
this gateway refused."""

import json
from unittest.mock import MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms import webhook_ingress
from gateway.platforms.webhook import WebhookAdapter, _INSECURE_NO_AUTH
from hermes_constants import get_hermes_home
from persistence import AuthorityRefusal
from tools.mcp.events import _load_state


@pytest.mark.asyncio
async def test_a_refused_event_keeps_its_place_in_the_stream(monkeypatch):
    (get_hermes_home() / "webhook_subscriptions.json").write_text(json.dumps({"mcp-lab": {
        "secret": _INSECURE_NO_AUTH, "prompt": "{data}",
        "mcp_event": {"server": "lab", "name": "issue.opened", "arguments": {}}}}), encoding="utf-8")
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 0}))
    admissions = iter([AuthorityRefusal("storage_unavailable"), None])

    async def admit(_adapter, _event):
        if refusal := next(admissions):
            raise refusal

    monkeypatch.setattr(webhook_ingress, "admit_producer", admit)
    body = json.dumps({"eventId": "evt-1", "data": {"n": 1}, "cursor": "after-evt-1"}).encode()

    async def deliver():
        async def read():
            return body
        request = MagicMock(headers={}, content_length=len(body), match_info={"route_name": "mcp-lab"}, read=read)
        response = await adapter._handle_webhook(request)
        return response.status, _load_state().get("mcp-lab", {}).get("cursor")

    assert await deliver() == (503, None)
    assert await deliver() == (202, "after-evt-1")
