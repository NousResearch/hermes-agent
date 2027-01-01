"""Buzz clients render the edit with the greatest whole-second created_at (#126080)."""

import json
import time

import pytest

from gateway.config import PlatformConfig
from tests.gateway._plugin_adapter_loader import load_plugin_adapter

CHANNEL = "ccc2bc1a-7a82-5a8f-8c4e-57a070cbe7cd"


@pytest.mark.asyncio
async def test_back_to_back_edits_get_strictly_later_created_at():
    """A streamed final sent right after its cursor frame must land in a later second."""
    adapter = load_plugin_adapter("buzz").BuzzAdapter(PlatformConfig(enabled=True, extra={
        "relay_url": "https://relay.example", "channels": [CHANNEL]}))
    adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 0, "seen": {}}
    signed_at = []

    async def fake_cli(args, *, input_text=None):
        signed_at.append(int(time.time()))  # the CLI signs with the current whole second
        return 0, json.dumps({"accepted": True, "event_id": f"edit{len(signed_at)}"}), ""

    adapter._run_cli = fake_cli
    await adapter.edit_message(CHANNEL, "orig1", "partial ▉")
    await adapter.edit_message(CHANNEL, "orig1", "partial answer", finalize=True)
    assert signed_at[1] > signed_at[0]
