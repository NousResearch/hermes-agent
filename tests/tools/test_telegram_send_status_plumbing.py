"""Status-message plumbing on the standalone Telegram path: ``hermes send --edit / --reply-to /
--no-preview / --preview``.

Bot API: ``editMessageText`` replaces a sent message's text (an edit never notifies); ``reply_parameters`` with
``allow_sending_without_reply`` anchors a message to an earlier one without failing when that one is gone;
``disable_web_page_preview`` / ``link_preview_options.is_disabled`` drops the link card. The bot is faked.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


def _install(monkeypatch, bot):
    """The plugin's standalone sender over a fake bot; the opt-in rich path is not eligible; mode ``all``."""
    from plugins.platforms.telegram import standalone
    import plugins.platforms.telegram.telegram_outbound as outbound
    monkeypatch.setattr(standalone, "_telegram_bot", lambda token, extra=None: bot)
    monkeypatch.setattr(outbound, "send_rich_standalone", AsyncMock(return_value=None))
    monkeypatch.setenv("HERMES_TELEGRAM_NOTIFICATIONS", "all")
    constants = SimpleNamespace(ParseMode=SimpleNamespace(MARKDOWN_V2="MarkdownV2", HTML="HTML"))
    monkeypatch.setitem(sys.modules, "telegram", SimpleNamespace(
        constants=constants, MessageEntity=lambda **kw: SimpleNamespace(**kw),
        ReplyParameters=lambda **kw: SimpleNamespace(**kw), LinkPreviewOptions=lambda **kw: SimpleNamespace(**kw)))
    monkeypatch.setitem(sys.modules, "telegram.constants", constants)
    for var in ("TELEGRAM_PROXY", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)


def _bot():
    bot = MagicMock()
    bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=11))
    bot.edit_message_text = AsyncMock(return_value=SimpleNamespace(message_id=7))
    return bot


# --- reply anchor ---------------------------------------------------------------------------------------------

def test_reply_to_anchors_only_the_first_chunk_and_survives_a_deleted_original(monkeypatch):
    from plugins.platforms.telegram.standalone import _send_telegram
    bot = _bot(); _install(monkeypatch, bot)
    res = asyncio.run(_send_telegram("tok", "123", "word " * 1500, reply_to="42", notify=True))
    assert res["success"] is True
    calls = bot.send_message.await_args_list
    assert len(calls) >= 2
    rp = calls[0].kwargs["reply_parameters"]
    assert (rp.message_id, rp.allow_sending_without_reply) == (42, True)
    assert all("reply_parameters" not in c.kwargs for c in calls[1:])
    assert all(not c.kwargs.get("disable_notification") for c in calls)   # the choice still rides every chunk


def test_no_reply_to_sends_no_reply_key(monkeypatch):
    from plugins.platforms.telegram.standalone import _send_telegram
    bot = _bot(); _install(monkeypatch, bot)
    asyncio.run(_send_telegram("tok", "123", "hello"))
    kw = bot.send_message.await_args.kwargs
    assert "reply_parameters" not in kw and "reply_to_message_id" not in kw


# --- edit -------------------------------------------------------------------------------------------------------

def test_edit_replaces_the_text_of_that_message(monkeypatch):
    from plugins.platforms.telegram.standalone import _edit_telegram
    bot = _bot(); _install(monkeypatch, bot)
    res = asyncio.run(_edit_telegram("tok", "123", "7", "**Working:** step 2", disable_link_previews=True))
    assert res == {"success": True, "platform": "telegram", "chat_id": "123", "message_id": "7", "edited": True}
    kw = bot.edit_message_text.await_args.kwargs
    assert kw["message_id"] == 7 and kw["chat_id"] == 123 and kw["disable_web_page_preview"] is True
    assert "disable_notification" not in kw          # editMessageText has no such parameter: an edit never rings
    bot.send_message.assert_not_awaited()


def test_edit_not_modified_is_success(monkeypatch):
    from plugins.platforms.telegram.standalone import _edit_telegram
    bot = _bot(); _install(monkeypatch, bot)
    bot.edit_message_text = AsyncMock(side_effect=Exception("Bad Request: message is not modified"))
    assert asyncio.run(_edit_telegram("tok", "123", "7", "same"))["success"] is True


def test_edit_gone_message_is_an_error_so_the_caller_can_send_fresh(monkeypatch):
    from plugins.platforms.telegram.standalone import _edit_telegram
    bot = _bot(); _install(monkeypatch, bot)
    bot.edit_message_text = AsyncMock(side_effect=Exception("Bad Request: message to edit not found"))
    res = asyncio.run(_edit_telegram("tok", "123", "7", "x"))
    assert "error" in res and "not found" in res["error"]
    bot.send_message.assert_not_awaited()


def test_edit_too_long_is_refused_without_calling_telegram(monkeypatch):
    from plugins.platforms.telegram.standalone import _edit_telegram
    bot = _bot(); _install(monkeypatch, bot)
    res = asyncio.run(_edit_telegram("tok", "123", "7", "x" * 5000))
    assert "too long" in res["error"]
    bot.edit_message_text.assert_not_awaited()


def test_edit_parse_failure_falls_back_to_plain(monkeypatch):
    from plugins.platforms.telegram.standalone import _edit_telegram
    bot = _bot(); _install(monkeypatch, bot)
    bot.edit_message_text = AsyncMock(side_effect=[Exception("Can't parse entities"), SimpleNamespace(message_id=7)])
    assert asyncio.run(_edit_telegram("tok", "123", "7", "**x**"))["success"] is True
    assert bot.edit_message_text.await_args_list[1].kwargs["parse_mode"] is None


# --- link previews -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("link_preview, extra, expected", [
    (None, {}, False), (None, {"disable_link_previews": True}, True),
    (False, {}, True), (True, {"disable_link_previews": True}, False)])
def test_per_message_preview_choice_beats_the_setting(monkeypatch, link_preview, extra, expected):
    from plugins.platforms.telegram import standalone
    seen = {}

    async def fake_send_telegram(*a, **kw):
        seen.update(kw)
        return {"success": True}
    monkeypatch.setattr(standalone, "_send_telegram", fake_send_telegram)
    asyncio.run(standalone.standalone_send(SimpleNamespace(token="t", extra=extra), "1", "hi", link_preview=link_preview))
    assert seen["disable_link_previews"] is expected


@pytest.mark.parametrize("kw", [{}, {"reply_to": "42"}, {"link_preview": False}, {"reply_to": "42", "link_preview": True}])
def test_send_to_platform_passes_reply_and_preview_to_the_plugin_sender(monkeypatch, kw):
    from gateway.config import Platform
    import gateway.outbound.send as smt
    seen = {}

    async def fake_sender(pconfig, chat_id, message, *, thread_id=None, media_files=None, force_document=False,
                          notify=None, reply_to=None, link_preview=None):
        seen.update(reply_to=reply_to, link_preview=link_preview)
        return {"success": True}
    monkeypatch.setattr(smt, "_plugin_standalone_sender", lambda name, **k: (fake_sender, None))
    asyncio.run(smt._send_to_platform(Platform.TELEGRAM, SimpleNamespace(token="t", extra={}), "1", "hi", **kw))
    assert seen == {"reply_to": kw.get("reply_to"), "link_preview": kw.get("link_preview")}


def test_reply_skips_the_rich_path(monkeypatch):
    import plugins.platforms.telegram.telegram_outbound as outbound
    from plugins.platforms.telegram.standalone import _send_telegram
    bot = _bot(); _install(monkeypatch, bot)
    rich = AsyncMock(return_value=None)
    monkeypatch.setattr(outbound, "send_rich_standalone", rich)
    asyncio.run(_send_telegram("tok", "1", "hi", reply_to="5"))
    rich.assert_not_awaited()
    asyncio.run(_send_telegram("tok", "1", "hi"))
    rich.assert_awaited_once()


BOARD = "https://board.example.com/ABC/issues/ABC-100"


@pytest.mark.parametrize("text, expected", [
    (f"**Done:** [ABC-100]({BOARD}) silent notices", False),                              # routine ticket link
    (f"[ABC-100]({BOARD}) and [ABC-99](https://board.example.com/ABC/issues/ABC-99)", False),
    (f"[ABC-98]({BOARD}): the paper is https://arxiv.org/abs/2609.01234.", "https://arxiv.org/abs/2609.01234"),
    ("Read https://arxiv.org/abs/1 first, then [ABC-1](" + BOARD + ")", None),              # first link is the point
    ("no links at all", None),
    ("https://sub.board.example.com/x", False),                                               # subdomains count
    ("https://notboard.example.com.evil.example/x", None),                                    # suffix tricks don't
])
def test_skip_hosts_rule(text, expected):
    from plugins.platforms.telegram.link_previews import link_preview_choice, parse_skip_hosts
    assert link_preview_choice(text, parse_skip_hosts(["https://board.example.com/"])) == expected


def test_markdown_v2_escapes_are_not_part_of_the_url():
    from plugins.platforms.telegram.link_previews import link_preview_choice
    text = "[ABC\\-98](https://board.example.com/ABC/issues/ABC\\-98) https://arxiv.org/abs/2609\\.01234"
    assert link_preview_choice(text, ("board.example.com",)) == "https://arxiv.org/abs/2609.01234"


def test_skip_hosts_parsing():
    from plugins.platforms.telegram.link_previews import parse_skip_hosts
    assert parse_skip_hosts("board.example.com, https://X.example:8443/a  x.example") == ("board.example.com", "x.example")
    assert parse_skip_hosts(None) == ()


def test_skip_hosts_off_leaves_everything_alone():
    from plugins.platforms.telegram.link_previews import link_preview_choice
    assert link_preview_choice(f"[ABC-100]({BOARD})", ()) is None


def test_standalone_send_uses_the_other_link_for_the_card(monkeypatch):
    from plugins.platforms.telegram.standalone import _send_telegram
    bot = _bot(); _install(monkeypatch, bot)
    asyncio.run(_send_telegram("tok", "1", f"[ABC-98]({BOARD}) https://arxiv.org/abs/1",
                               preview_url="https://arxiv.org/abs/1"))
    assert bot.send_message.await_args.kwargs["link_preview_options"].url == "https://arxiv.org/abs/1"


@pytest.mark.parametrize("extra, link_preview, expected", [
    ({"link_preview_skip_hosts": ["board.example.com"]}, None, (True, None)),
    ({"link_preview_skip_hosts": ["board.example.com"]}, True, (False, None)),
    ({}, None, (False, None)),
])
def test_the_per_message_choice_beats_the_skipped_hosts(extra, link_preview, expected):
    from plugins.platforms.telegram.link_previews import preview_for
    assert preview_for(extra, f"**Done:** [ABC-1]({BOARD})", link_preview) == expected


# --- CLI ---------------------------------------------------------------------------------------------------------------

def _run_cli(monkeypatch, argv):
    from hermes_cli import send_cmd
    calls = []
    import gateway.outbound.send as smt
    monkeypatch.setattr(smt, "send_message_tool",
                        lambda args: calls.append(args) or json.dumps({"success": True, "message_id": "7"}))
    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    parser = argparse.ArgumentParser()
    send_cmd.register_send_subparser(parser.add_subparsers())
    with pytest.raises(SystemExit) as exit_:
        send_cmd.cmd_send(parser.parse_args(["send", *argv]))
    return exit_.value.code, calls


def test_cli_edit_becomes_an_edit_action(monkeypatch):
    code, calls = _run_cli(monkeypatch, ["-t", "telegram:1", "--edit", "7", "--no-preview", "new text"])
    assert code == 0
    assert calls[0] == {"action": "edit", "target": "telegram:1", "message": "new text", "edit_message_id": "7",
                        "link_preview": False}


def test_cli_reply_to_and_preview(monkeypatch):
    code, calls = _run_cli(monkeypatch, ["-t", "telegram:1", "--reply-to", "42", "--notify", "--preview", "done"])
    assert code == 0
    assert calls[0]["reply_to"] == "42" and calls[0]["notify"] is True and calls[0]["link_preview"] is True
    assert calls[0]["action"] == "send"


@pytest.mark.parametrize("argv", [
    ["-t", "telegram:1", "--edit", "7", "--notify", "x"],        # an edit cannot notify
    ["-t", "telegram:1", "--edit", "7", "--reply-to", "3", "x"],  # nor reply
    ["-t", "telegram:1", "--edit", "abc", "x"],                   # ids are numeric
    ["-t", "telegram:1", "--reply-to", "x1", "x"],
    ["-t", "discord:#ops", "--edit", "7", "x"],                   # Telegram only
    ["-t", "slack:C1", "--no-preview", "x"],
])
def test_cli_refuses_what_it_cannot_do(monkeypatch, argv):
    code, calls = _run_cli(monkeypatch, argv)
    assert code == 2 and calls == []


def test_edit_action_refuses_other_platforms_and_bad_ids():
    from gateway.outbound.send import send_message_tool
    out = json.loads(send_message_tool({"action": "edit", "target": "telegram:1", "message": "x", "edit_message_id": "a"}))
    assert "error" in out


def test_edit_without_a_chat_id_uses_the_home_channel(monkeypatch):
    import gateway.outbound.send as smt
    from plugins.platforms.telegram import standalone
    pconfig = SimpleNamespace(token="t", extra={})
    edit = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(smt, "_resolve_tool_target", lambda target: ("telegram", None, None, None))
    monkeypatch.setattr(smt, "_resolve_platform_config", lambda name, config: ("telegram", pconfig, None, None))
    monkeypatch.setattr(smt, "_authorize_relay_target", lambda *a, **kw: None)
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: SimpleNamespace(platforms={
        "telegram": pconfig}, get_home_channel=lambda platform: SimpleNamespace(chat_id="99", thread_id=None)))
    monkeypatch.setattr(standalone, "standalone_edit", edit)
    out = json.loads(smt.send_message_tool({"action": "edit", "target": "telegram", "message": "x", "edit_message_id": "7"}))
    assert out == {"success": True}
    assert edit.await_args.args == (pconfig, "99", "7", "x")
