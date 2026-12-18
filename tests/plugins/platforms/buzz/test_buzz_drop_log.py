"""An addressed Buzz message dropped by the allow-list is logged at INFO with its profile."""

import logging

import pytest

from gateway.config import PlatformConfig
from tests.gateway._plugin_adapter_loader import load_plugin_adapter

BuzzAdapter = load_plugin_adapter("buzz").BuzzAdapter

SELF_PUBKEY = "b" * 64
ALLOWED_PUBKEY = "c" * 64
STRANGER_PUBKEY = "d" * 64
CHANNEL = "11111111-2222-3333-4444-555555555555"


def _adapter():
    adapter = BuzzAdapter(PlatformConfig(enabled=True, extra={"relay_url": "https://test.relay"}))
    adapter._self_pubkey = SELF_PUBKEY
    adapter._display_name = "Chip"
    adapter._allowed_pubkeys = {ALLOWED_PUBKEY}
    adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 0, "seen": {}}
    adapter.dispatched = []

    async def capture(**kwargs):
        adapter.dispatched.append(kwargs)

    adapter._dispatch_message = capture
    return adapter


@pytest.mark.asyncio
async def test_unauthorized_addressed_message_names_the_profile(caplog):
    adapter = _adapter()
    adapter.set_owner_profile("ops-bot")
    event = {
        "id": "e1", "pubkey": STRANGER_PUBKEY, "content": "@Chip hello", "created_at": 1, "kind": 9,
        "tags": [["h", CHANNEL], ["p", SELF_PUBKEY]],
    }

    with caplog.at_level(logging.INFO):
        await adapter._handle_event(CHANNEL, adapter._channel_state[CHANNEL], event)

    assert adapter.dispatched == []
    assert any(
        "ops-bot" in r.getMessage() and "not in BUZZ_ALLOWED_USERS" in r.getMessage()
        and r.levelno == logging.INFO for r in caplog.records
    )


@pytest.mark.asyncio
async def test_drop_log_without_owner_names_the_launch_profile(caplog):
    adapter = _adapter()
    event = {
        "id": "e2", "pubkey": STRANGER_PUBKEY, "content": "@Chip hello", "created_at": 1, "kind": 9,
        "tags": [["h", CHANNEL], ["p", SELF_PUBKEY]],
    }

    with caplog.at_level(logging.INFO):
        await adapter._handle_event(CHANNEL, adapter._channel_state[CHANNEL], event)

    assert any("Buzz[default]" in r.getMessage() for r in caplog.records)
