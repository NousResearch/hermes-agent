"""Exercise the Discord message action with a real discord.py command tree and modal."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
import pytest
from discord.ext import commands

from gateway.config import PlatformConfig
from plugins.platforms.discord.adapter import DiscordAdapter


@pytest.fixture
def select_text():
    config = PlatformConfig(enabled=True, token="test", extra={"allow_from": ["42"]})
    adapter = DiscordAdapter(config)
    adapter._derive_connect_gates()
    adapter._client = commands.Bot(command_prefix="!", intents=discord.Intents.default())
    adapter._register_slash_commands()
    tree = adapter._client.tree
    command = tree.get_command("Select Text", type=discord.AppCommandType.message)
    assert command is not None
    return command.callback


def interaction(user_id=42):
    return SimpleNamespace(
        user=SimpleNamespace(id=user_id, roles=[]),
        channel_id=123,
        guild=None,
        response=AsyncMock(),
    )


@pytest.mark.asyncio
async def test_copy_preserves_message_and_discards_submitted_edits(select_text):
    content = "  **hello** <@42>\n```py\nprint('🦉')\n```  "
    message = SimpleNamespace(content=content, edit=AsyncMock())
    click = interaction()
    await select_text(click, message)

    click.response.send_message.assert_not_awaited()
    modal = click.response.send_modal.await_args.args[0]
    field = modal.children[0].component
    assert field.style is discord.TextStyle.paragraph
    assert field.default == content
    submit = interaction()
    fields = modal.to_components()
    fields[0]["component"]["value"] = "private edit"
    modal._refresh(submit, fields, {})
    assert field.value == "private edit"
    await modal.on_submit(submit)

    message.edit.assert_not_awaited()
    submit.response.send_message.assert_awaited_once()
    reply = submit.response.send_message.await_args
    assert reply.kwargs["ephemeral"] is True
    assert "private edit" not in str(reply)
    assert content not in reply.args[0]


@pytest.mark.asyncio
async def test_denied_user_never_sees_the_modal(select_text):
    click = interaction(user_id=99)
    await select_text(click, SimpleNamespace(content="private text"))
    click.response.send_modal.assert_not_awaited()
    reply = click.response.send_message.await_args
    assert reply.kwargs["ephemeral"] is True
    assert "private text" not in str(reply)


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["", "  \n", "a" * 3999 + "🦉"], ids=["empty", "blank", "too_long"])
async def test_unavailable_text_gets_a_private_explanation(select_text, content):
    click = interaction()
    await select_text(click, SimpleNamespace(content=content))
    click.response.send_modal.assert_not_awaited()
    assert click.response.send_message.await_args.kwargs["ephemeral"] is True


@pytest.mark.asyncio
async def test_message_at_input_limit_is_complete(select_text):
    content = "a" * 3998 + "🦉"
    click = interaction()
    await select_text(click, SimpleNamespace(content=content))
    modal = click.response.send_modal.await_args.args[0]
    assert modal.children[0].component.default == content
