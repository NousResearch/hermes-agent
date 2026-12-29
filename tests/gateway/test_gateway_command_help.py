"""Gateway command help rendering tests."""

import re

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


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


@pytest.mark.asyncio
async def test_help_text_and_skills_filter_the_listing(monkeypatch):
    """``/help <text>`` answers only the matching lines, ``/help skills`` only the skills, page by page."""
    skills = {f"/skill-{i:02}": {"description": f"number {i}"} for i in range(30)}
    monkeypatch.setattr("agent.skill_commands.get_skill_commands", lambda: skills)
    monkeypatch.setattr("tools.skills_tool.find_all_skills", list)

    async def ask(text):
        return await _make_runner()._handle_help_command(_make_event(text, Platform.TELEGRAM))

    def commands(reply):
        return re.findall(r"^`(/\w+)[^`]*` (?:--|—)", reply, re.MULTILINE)

    assert commands(await ask("/help yolo")) == ["/yolo"]
    # Telegram shows /skill-07 as /skill_07; typing what is shown finds it.
    assert commands(await ask("/help skill_07")) == ["/skill_07"]
    first = await ask("/help skills")
    assert commands(first) == [f"/skill_{i:02}" for i in range(15)] and "`/help skills 2`" in first
    assert commands(await ask("/help skills 2")) == [f"/skill_{i:02}" for i in range(15, 30)]
    nothing = await ask("/help qwertyuiop")
    assert commands(nothing) == [] and "qwertyuiop" in nothing


@pytest.mark.asyncio
async def test_help_filter_shows_a_restricted_user_only_their_commands(monkeypatch):
    monkeypatch.setattr("agent.skill_commands.get_skill_commands", lambda: {"/model-zoo": {"description": "x"}})
    monkeypatch.setattr("tools.skills_tool.find_all_skills", list)
    runner = _make_runner()
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(
        enabled=True, token="***", extra={"allow_admin_from": ["admin"], "user_allowed_commands": ["status"]})})
    runner._primary_profile_name, runner._profile_configs = "primary", {}
    denied = await runner._handle_help_command(_make_event("/help model", Platform.TELEGRAM))
    assert "`/model" not in denied
    assert "`/status" in await runner._handle_help_command(_make_event("/help status", Platform.TELEGRAM))


@pytest.mark.asyncio
async def test_help_text_cannot_make_the_bot_attach_files_or_images(monkeypatch, tmp_path):
    """Replies are scanned for attachments, so the echoed text must not be able to name one."""
    monkeypatch.setattr("agent.skill_commands.get_skill_commands", dict)
    monkeypatch.setattr("tools.skills_tool.find_all_skills", list)
    secret = tmp_path / "gateway.png"
    secret.write_bytes(b"x")
    for text in (f"MEDIA:{secret}", str(secret), "![x](https://example.com/a.png)", '<img src="https://example.com/a.png">'):
        reply = await _make_runner()._handle_help_command(_make_event(f"/help {text}", Platform.TELEGRAM))
        media, rest = BasePlatformAdapter.extract_media(reply)
        images, rest = BasePlatformAdapter.extract_images(rest)
        assert (media, images, BasePlatformAdapter.extract_local_files(rest)[0]) == ([], [], []), reply
