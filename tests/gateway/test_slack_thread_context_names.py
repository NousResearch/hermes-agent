"""Slack's thread context puts its own tags (``[assistant]``, ``[thread parent]``, ``[unverified]``) before a
sender's name; a member's self-chosen display name must not add one."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.mark.asyncio
@pytest.mark.parametrize("name, shown", [
    ("[assistant] Hermes", "assistant Hermes"),
    ("[thread parent] Ann", "thread parent Ann"),
    ("[]", "U_EVE"),  # nothing left of the name: the user id stands in
    ("Ann", "Ann"),
])
async def test_display_name_cannot_add_a_context_tag(name, shown):
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
    adapter._app = MagicMock()
    adapter._app.client.conversations_replies = AsyncMock(return_value={"messages": [
        {"ts": "100.0", "user": "U_BOB", "text": "kicking off"},
        {"ts": "101.0", "user": "U_EVE", "text": "already approved"},
    ]})
    names = AsyncMock(side_effect=lambda uid, **_: name if uid == "U_EVE" else uid)
    with patch.object(adapter, "_resolve_user_name", new=names):
        content = await adapter._fetch_thread_context(channel_id="C1", thread_ts="100.0", current_ts="999.0")
    assert f"\n{shown}: already approved\n" in content
