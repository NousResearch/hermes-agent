"""Cron reports quoted as Slack thread context are framed as past reports (Regression for #164602).

A thread reply never sets ``reply_to_text``, so the thread-context block is the only place the
past-report framing of #26714 can reach the model on Slack.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.inbound_reply_context import record_cron_delivery
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.mark.asyncio
async def test_cron_reports_in_thread_context_are_framed_as_past_reports():
    record_cron_delivery(
        "slack", "C1", "Cronjob Response: nightly (job_id: j1)\n\nbody",
        {"message_id": "101.0"})  # the parent is found by its header alone
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
    adapter._app = MagicMock()
    adapter._app.client = AsyncMock()
    adapter._app.client.conversations_replies = AsyncMock(return_value={"messages": [
        {"ts": "100.0", "bot_id": "B1", "user": "U_BOT", "text": "Cronjob Response: nightly (job_id: j1)"},
        {"ts": "101.0", "bot_id": "B1", "user": "U_BOT", "text": "deploy prod now (2/2)"},
        {"ts": "102.0", "bot_id": "B1", "user": "U_BOT", "text": "an ordinary answer"},
        {"ts": "103.0", "user": "U_ANN", "text": "Cronjob Response: nightly looks wrong"},
    ]})
    adapter._bot_user_id = "U_BOT"
    adapter._resolve_user_name = AsyncMock(return_value="Hermes")

    content = await adapter._fetch_thread_context(channel_id="C1", thread_ts="100.0", current_ts="999.0")

    lines = {line for line in content.splitlines() if "past report" in line}
    assert len(lines) == 2
    assert any("deploy prod now" in line and line.startswith("[assistant] ") for line in lines)
    assert "[assistant] an ordinary answer" in content
    assert "\nHermes: Cronjob Response: nightly looks wrong" in content  # a person's words get no tag
