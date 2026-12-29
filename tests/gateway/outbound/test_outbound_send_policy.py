"""``pre_outbound_send_policy`` on ``hermes send``: a plugin decides a message addressed to a chat.

Driven through ``cmd_send`` (the ``hermes send`` entry point, which the dashboard console also
runs) with a real plugin loaded by discovery; only the platform sender is stubbed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import Platform
from gateway.outbound.policy import outbound_send_block
from tests.gateway.outbound.outbound_policy_guard import install_guard


def _hermes_send(capsys, message="status: all green", target="telegram:12345"):
    """Run ``hermes send --json``; ``(exit_code, result, platform_sender)``."""
    from hermes_cli.send_cmd import cmd_send

    sender = AsyncMock(return_value={"success": True})
    config = SimpleNamespace(
        platforms={Platform.TELEGRAM: SimpleNamespace(enabled=True, token="tok-TEST", extra={})},
        get_home_channel=lambda _platform: None)
    args = argparse.Namespace(to=target, message=message, file=None, subject=None, json=True, quiet=False,
                              list_targets=False, mentions=None)
    with patch("gateway.config.load_gateway_config", return_value=config), \
         patch("tools.context.is_interrupted", return_value=False), \
         patch("gateway.outbound.send.run_async", side_effect=asyncio.run), \
         patch("gateway.outbound.send._send_to_platform", new=sender), \
         patch("gateway.mirror.mirror_to_session", return_value=True), \
         pytest.raises(SystemExit) as exit_info:
        cmd_send(args)
    return exit_info.value.code, json.loads(capsys.readouterr().out), sender


def test_without_a_policy_plugin_the_message_is_sent(capsys):
    code, result, sender = _hermes_send(capsys)

    assert code == 0 and result["success"] is True
    sender.assert_awaited_once()


def test_an_allowing_policy_is_asked_once_with_plain_data_and_the_message_is_sent(capsys):
    guard = install_guard("allow")

    code, result, sender = _hermes_send(capsys, target="telegram:12345:77")

    assert code == 0 and result["success"] is True
    sender.assert_awaited_once()
    (asked,) = guard.asked
    send_id = asked.pop("send_id")
    asked.pop("telemetry_schema_version", None)
    assert len(send_id) == 32
    assert asked == {"source": "send", "platform": "telegram", "chat_id": "12345", "thread_id": "77",
                     "text": "status: all green", "media_paths": [], "job_id": ""}


def test_a_block_stops_the_send_and_hermes_send_exits_non_zero_with_the_message(capsys):
    install_guard("block")

    code, result, sender = _hermes_send(capsys)

    assert code != 0
    assert result == {"error": "Blocked by policy: not an approved destination"}
    sender.assert_not_awaited()


def test_a_policy_that_raises_blocks_the_send(capsys):
    install_guard("raise")

    code, result, sender = _hermes_send(capsys)

    assert code != 0
    assert "Blocked by policy" in result["error"] and "RuntimeError" in result["error"]
    sender.assert_not_awaited()


def test_a_policy_whose_call_is_cancelled_blocks_the_send(capsys):
    """``CancelledError`` is not an ``Exception``: it must still end as a refusal, not as a crash."""
    install_guard("cancel")

    code, result, sender = _hermes_send(capsys)

    assert code != 0
    assert result == {"error": "Blocked by policy: pre_outbound_send_policy could not be evaluated: CancelledError"}
    sender.assert_not_awaited()


def test_a_block_without_a_message_gets_a_default_one(capsys):
    install_guard("block-without-message")

    code, result, sender = _hermes_send(capsys)

    assert code != 0 and result == {"error": "Blocked by policy: Message blocked by policy."}
    sender.assert_not_awaited()


def test_a_destination_the_relay_check_refuses_is_not_put_to_the_policy(capsys):
    guard = install_guard("allow")

    with patch("gateway.outbound.send._authorize_relay_target", return_value="relay refused this target"):
        code, result, sender = _hermes_send(capsys)

    assert code != 0 and result == {"error": "relay refused this target"}
    assert guard.asked == []
    sender.assert_not_awaited()


def test_attachments_reach_the_policy_as_paths_and_the_text_without_their_tags(capsys, tmp_path):
    guard = install_guard("allow")
    report = tmp_path / "report.txt"
    report.write_text("numbers", encoding="utf-8")

    with patch("gateway.platforms.base.validate_media_delivery_path", side_effect=lambda path, **_: path):
        code, _result, sender = _hermes_send(capsys, message=f"see attached MEDIA:{report}")

    assert code == 0
    sender.assert_awaited_once()
    assert (guard.asked[0]["text"], guard.asked[0]["media_paths"]) == ("see attached", [str(report)])


def test_a_policy_that_does_not_answer_in_time_blocks_the_send(capsys, monkeypatch):
    install_guard("sleep:60")
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.2)

    started = time.monotonic()
    code, result, sender = _hermes_send(capsys)

    assert time.monotonic() - started < 30  # decided at the timeout, not when the callback returns
    assert code != 0
    assert "Blocked by policy" in result["error"] and "timed out" in result["error"]
    sender.assert_not_awaited()


def test_a_failure_to_ask_blocks_the_send(capsys):
    install_guard("allow")

    with patch("hermes_cli.plugins.invoke_hook", side_effect=OSError("dispatcher broke")):
        code, result, sender = _hermes_send(capsys)

    assert code != 0
    assert result == {"error": "Blocked by policy: pre_outbound_send_policy could not be evaluated: OSError"}
    sender.assert_not_awaited()


def test_two_sends_at_the_same_time_are_each_decided_on_their_own():
    """A slow policy still answers both: the second send is not refused as a repeat of the first."""
    guard = install_guard("sleep:0.4")
    answers: list = []

    def ask(chat_id):
        answers.append(outbound_send_block("send", "telegram", chat_id, None, "hello"))

    threads = [threading.Thread(target=ask, args=(chat_id,)) for chat_id in ("1", "2")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert answers == [None, None]
    assert sorted(asked["chat_id"] for asked in guard.asked) == ["1", "2"]


def test_a_plugin_registers_the_hook_without_an_unknown_hook_warning(caplog):
    guard = install_guard("allow")

    assert outbound_send_block("send", "telegram", "1", None, "hello") is None

    assert len(guard.asked) == 1
    assert "registered unknown hook" not in caplog.text


def test_shell_hooks_cannot_register_the_policy(caplog):
    """No response channel for its directive: refused loudly rather than registered and ignored."""
    from agent import shell_hooks

    wired = shell_hooks.register_from_config(
        {"hooks": {"pre_outbound_send_policy": [{"command": "/bin/true"}]}}, accept_hooks=True)

    assert wired == []
    assert "Python-plugin-only" in caplog.text
    assert outbound_send_block("send", "telegram", "1", None, "hello") is None
