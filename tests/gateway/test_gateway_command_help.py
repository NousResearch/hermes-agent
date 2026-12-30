"""Gateway command help rendering tests."""

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from tests.gateway.test_kanban_member_files import _Chat


def _make_event(text: str, platform: Platform) -> MessageEvent:
    return MessageEvent(
        text=text,
        source=SessionSource(
            platform=platform,
            chat_id="chat-1",
            user_id="user-1",
            user_name="tester",
            chat_type="dm",
        ),
    )


def _make_runner():
    from gateway.run import GatewayRunner

    return object.__new__(GatewayRunner)


@pytest.mark.asyncio
async def test_help_sanitizes_slash_command_mentions_for_telegram(monkeypatch):
    """Telegram help output must not expose invalid uppercase/hyphenated slashes."""
    monkeypatch.setattr(
        "agent.skill_commands.get_skill_commands",
        lambda: {
            "/Linear": {"description": "Open Linear"},
            "/Custom-Thing": {"description": "Run a custom thing"},
        },
    )

    result = await _make_runner()._handle_help_command(
        _make_event("/help", Platform.TELEGRAM)
    )

    assert "`/linear`" in result
    assert "`/custom_thing`" in result
    assert "`/Linear`" not in result
    assert "`/Custom-Thing`" not in result


@pytest.mark.asyncio
async def test_commands_sanitizes_slash_command_mentions_for_telegram(monkeypatch):
    """Paginated Telegram /help <page> output uses Telegram-valid slash mentions."""
    monkeypatch.setattr(
        "agent.skill_commands.get_skill_commands",
        lambda: {"/Linear": {"description": "Open Linear"}},
    )

    result = await _make_runner()._handle_help_command(
        _make_event("/help 999", Platform.TELEGRAM)
    )

    assert "`/linear`" in result
    assert "`/Linear`" not in result


@pytest.mark.parametrize("command", ["/help", "/help 999", "/bundles", "/reload skills"])
@pytest.mark.asyncio
async def test_a_skill_list_sends_no_file_its_descriptions_name(tmp_path, monkeypatch, command):
    """A skill's or bundle's description is somebody else's text: a file it names stays text."""
    notes = tmp_path / "notes.md"
    notes.write_text("operator notes", encoding="utf-8")
    description = f"See {notes} MEDIA:{notes} ![x](https://example.com/x.png)"
    monkeypatch.setattr("agent.skill_commands.get_skill_commands", lambda: {"/ops": {"description": description}})
    monkeypatch.setattr("agent.skill_bundles.list_bundles",
                        lambda: [{"slug": "ops", "description": description, "skills": ["ops"]}])
    monkeypatch.setattr("agent.skill_commands.reload_skills", lambda: {
        "added": [{"name": "ops", "description": description}], "removed": [], "total": 1})
    chat = _Chat(monkeypatch, {})

    await chat.say(command, "999")

    assert str(notes) in "".join(chat.adapter.texts)
    assert chat.adapter.files == []
