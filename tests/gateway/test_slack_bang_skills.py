"""Slack bang input resolves installed skills in both messages and replies."""

import pytest

from gateway.platforms.event import MessageType

pytest_plugins = ("tests.gateway.test_slack",)  # adapter fixture


@pytest.mark.asyncio
@pytest.mark.parametrize("mentioned_reply", [False, True])
async def test_bang_dispatches_installed_skill(adapter, tmp_path, monkeypatch, mentioned_reply):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skill = tmp_path / "skills" / "my-report"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: my-report\ndescription: Daily report\n---\nSummarize today.\n")
    event = {"text": "!my-report today", "user": "U_USER", "channel": "D123", "channel_type": "im", "ts": "123.001"}
    if mentioned_reply:
        event.update(text="<@U_BOT> !my-report today", channel="C123", channel_type="channel", thread_ts="122.001")

    await adapter._handle_slack_message(event)

    message = adapter.handle_message.await_args.args[0]
    assert message.message_type == MessageType.COMMAND
    assert message.text == "/my-report today"


@pytest.mark.asyncio
async def test_unknown_bang_stays_plain_text(adapter):
    text = "!definitely-not-a-skill hi"
    await adapter._handle_slack_message(
        {"text": text, "user": "U_USER", "channel": "D123", "channel_type": "im", "ts": "123.001"})

    message = adapter.handle_message.await_args.args[0]
    assert message.message_type == MessageType.TEXT
    assert message.text == text
