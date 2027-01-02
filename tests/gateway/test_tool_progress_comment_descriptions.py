"""Comment-label config and turn-local rendering contracts."""

import queue

import pytest

import hermes_yaml as yaml
from agent import display
from gateway.config import Platform
from gateway.display_config import resolve_display_setting
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from hermes_cli.config_defaults import DEFAULT_CONFIG
from tests.gateway.test_run_progress_topics import ProgressCaptureAdapter, _make_runner


@pytest.mark.parametrize("platform", ["telegram", "slack", "discord", "mattermost"])
def test_comment_labels_are_default_off_and_platform_overridable(platform):
    key = "tool_progress_comment_descriptions"
    assert DEFAULT_CONFIG["display"][key] is False
    assert resolve_display_setting({}, platform, key) is False
    cfg = {"display": {key: True, "platforms": {platform: {key: "false"}}}}
    assert resolve_display_setting(cfg, platform, key) is False
    cfg["display"]["platforms"][platform][key] = 0
    assert resolve_display_setting(cfg, platform, key) is False
    cfg["display"]["platforms"][platform][key] = 1
    assert resolve_display_setting(cfg, platform, key) is True
    cfg["display"]["platforms"][platform][key] = "true"
    assert resolve_display_setting(cfg, platform, key) is True
    cfg["display"]["platforms"][platform][key] = None
    assert resolve_display_setting(cfg, platform, key) is True


@pytest.mark.parametrize("value", [False, "false", "off", "0", "invalid", {}, [True], 2])
def test_opt_in_requires_recognized_value(value):
    assert resolve_display_setting({"display": {"tool_progress_comment_descriptions": value}}, "telegram", "tool_progress_comment_descriptions") is False


def test_invalid_comment_override_warns_and_inherits_global(caplog):
    key = "tool_progress_comment_descriptions"
    cfg = {"display": {key: True, "platforms": {"telegram": {key: "treu"}}}}
    assert resolve_display_setting(cfg, "telegram", key) is True
    assert key in caplog.text and "treu" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [".inf", "-.inf"])
async def test_infinite_preview_length_does_not_block_turn_with_progress_off(monkeypatch, length):
    import gateway.run as gateway_run

    config = yaml.safe_load(f"""
        display:
          tool_progress: off
          tool_preview_length: 12
          platforms:
            telegram:
              tool_preview_length: {length}
    """)
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: config)
    owner = _make_runner(ProgressCaptureAdapter())
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="chat", chat_type="group")
    ctx, _, _ = owner._run_agent_build_turn_context(
        owner._run_agent_display_settings(source), None, message="hello", source=source,
        session_key=None, run_generation=None,
    )
    assert not ctx.tool_progress_enabled
    assert ctx.tool_preview_length == 12


class CodeAdapter(ProgressCaptureAdapter):
    supports_code_blocks = True


def make_turn(*, enabled=True, cap=40, friendly=True, mode="all", grouping="accumulate"):
    adapter = CodeAdapter()
    owner = _make_runner(adapter)
    ctx = TurnContext(
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="chat", chat_type="group"),
        progress_queue=queue.Queue(), progress_mode=mode, progress_grouping=grouping, tool_progress_enabled=True,
        tool_progress_comment_descriptions=enabled, tool_preview_length=cap, friendly_tool_labels=friendly,
    )
    return TurnRunner(owner, ctx), ctx


def test_comment_branch_resets_terminal_fence_and_keeps_native_invalid_fallback():
    runner, ctx = make_turn()
    assert "```" in runner._progress_build_message("terminal", "echo raw", {"command": "echo raw"})
    assert ctx.last_was_terminal_block[0]
    label = runner._progress_build_message("terminal", None, {"command": "# Check status #\ngit status"})
    assert label.endswith("Running: Check status") and "```" not in label
    assert not ctx.last_was_terminal_block[0]
    fallback = runner._progress_build_message("terminal", "echo raw", {"command": "echo raw"})
    assert "terminal" in fallback and "```" in fallback


def test_interleaved_turns_keep_flag_cap_and_friendly_settings_in_every_compact_branch(monkeypatch):
    a, _ = make_turn(enabled=True, cap=12, friendly=True)
    b, _ = make_turn(enabled=False, cap=25, friendly=False)
    c, _ = make_turn(enabled=True, cap=25, friendly=False)
    monkeypatch.setattr(display, "_tool_preview_max_len", 1)
    monkeypatch.setattr(display, "_friendly_tool_labels", False)
    args = {"code": "# Check branch and status #\nprint('ok')"}
    assert a._progress_build_message("execute_code", "raw", args).endswith("Running code: Check bra...")
    assert "Running code" not in b._progress_build_message("execute_code", "raw", args)
    assert c._progress_build_message("execute_code", "raw", args).endswith("Check branch and status")
    plain = {"code": "abcdefghijklmnopqrstuvwx"}
    assert a._progress_build_message("execute_code", "raw", plain).endswith("Running code abcdefghi...")
    assert b._progress_build_message("execute_code", "raw", plain).endswith('"abcdefghijklmnopqrstuvwx"')
    command = {"command": "abcdefghijklmnopqrstuvwx"}
    assert "abcdefghi..." in a._progress_build_message("terminal", "raw", command)
    assert "abcdefghijklmnopqrstuvwx" in b._progress_build_message("terminal", "raw", command)


@pytest.mark.parametrize("mode,expected", [("all", 3), ("new", 2)])
def test_native_dedup_and_new_mode_still_own_emission(mode, expected):
    runner, ctx = make_turn(mode=mode)
    for tool, key in [("terminal", "command"), ("terminal", "command"), ("execute_code", "code")]:
        runner.progress_callback("tool.started", tool, "raw", {key: "# Check status #\npass"})
    entries = list(ctx.progress_queue.queue)
    assert len(entries) == expected
    if mode == "all":
        assert entries[1] == ("__dedup__", entries[0], 1)
    assert entries[-1].endswith("Running code: Check status")

@pytest.mark.asyncio
async def test_real_turn_construction_snapshots_all_comment_dependencies(monkeypatch):
    import gateway.run as gateway_run

    adapter = CodeAdapter()
    owner = _make_runner(adapter)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="chat", chat_type="group")
    config = {"display": {"tool_progress": "all", "tool_progress_comment_descriptions": True,
                          "tool_preview_length": 12, "friendly_tool_labels": True}}
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: config)
    disp_a = owner._run_agent_display_settings(source)
    ctx_a, a, _ = owner._run_agent_build_turn_context(
        disp_a, None, message="a", source=source, session_key=None, run_generation=None)
    config = {"display": {"tool_progress": "all", "tool_progress_comment_descriptions": False,
                          "tool_preview_length": 25, "friendly_tool_labels": "false"}}
    disp_b = owner._run_agent_display_settings(source)
    ctx_b, b, _ = owner._run_agent_build_turn_context(
        disp_b, None, message="b", source=source, session_key=None, run_generation=None)
    assert (ctx_a.tool_progress_comment_descriptions, ctx_a.tool_preview_length, ctx_a.friendly_tool_labels) == (True, 12, True)
    assert (ctx_b.tool_progress_comment_descriptions, ctx_b.tool_preview_length, ctx_b.friendly_tool_labels) == (False, 25, False)
    args = {"code": "# Check branch and status #\nprint('ok')"}
    assert a._progress_build_message("execute_code", "raw", args).endswith("Running code: Check bra...")
    assert "Running code" not in b._progress_build_message("execute_code", "raw", args)


@pytest.mark.parametrize("platform", ["telegram", "slack", "discord", "mattermost"])
def test_platform_formatters_cannot_reactivate_comment_markup(platform):
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.slack.adapter import SlackAdapter
    from plugins.platforms.discord.adapter import DiscordAdapter
    from plugins.platforms.mattermost.adapter import MattermostAdapter

    cls = {"telegram": TelegramAdapter, "slack": SlackAdapter,
           "discord": DiscordAdapter, "mattermost": MattermostAdapter}[platform]
    runner, _ = make_turn(cap=200)
    text = runner._progress_build_message("terminal", "raw", {
        "command": "# **Check** `branch` @everyone <@123> <!channel> <b>safe</b> [doc](http://123) http://localhost www.test.org #\necho ok"
    })
    expected = "Running: Check branch everyone 123 channel b safe b doc http 123 http localhost www test org"
    assert text.endswith(expected)
    # These methods perform the production markdown conversion without transport I/O.
    wire = cls.format_message(object.__new__(cls), text)
    assert wire.endswith(expected)
    for token in ("@", "<", ">", "`", "*", "[", "]", "://", "www."):
        assert token not in wire
