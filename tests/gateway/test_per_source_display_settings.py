"""Per-source display overrides from ``BasePlatformAdapter.display_settings_for_source``.

One adapter can front surfaces with different delivery semantics (an editable channel and a
permanent direct-message transcript). The hook layers validated overrides onto the turn's copy of
the profile config. A malformed override must fail closed: an unrecognised ``tool_progress`` would
otherwise inherit the platform default, which can be the preview-bearing ``all``.
"""

import importlib
import logging
import queue
from types import SimpleNamespace

import pytest

from gateway.config import Platform, PlatformConfig, StreamingConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.session import SessionSource

DIRECT_OVERRIDES = {
    "tool_progress": "names",
    "tool_progress_grouping": "separate",
    "interim_assistant_messages": True,
    "show_reasoning": False,
    "thinking_progress": False,
    "streaming": False,
}


class RouteAdapter(BasePlatformAdapter):
    """Direct chats (``direct:*``) get their own display settings; every other chat gets none."""

    def __init__(self, platform=Platform.TELEGRAM):
        super().__init__(PlatformConfig(enabled=True, token="***"), platform)

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        return SendResult(success=True, message_id="m1")

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}

    def display_settings_for_source(self, source):
        return dict(DIRECT_OVERRIDES) if source.chat_id.startswith("direct:") else {}


def _runner(adapter):
    gateway_run = importlib.import_module("gateway.run")
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {adapter.platform: adapter}
    runner._voice_mode, runner._prefill_messages, runner._running_agents = {}, [], {}
    runner._ephemeral_system_prompt, runner._reasoning_config, runner._fallback_model = "", None, None
    runner._provider_routing, runner._session_db = {}, None
    runner.session_store = SimpleNamespace(_entries={}, _save=lambda: None)
    runner.hooks = SimpleNamespace(loaded_hooks=False)
    runner.config = SimpleNamespace(thread_sessions_per_user=False, group_sessions_per_user=False, stt_enabled=False)
    return runner


def _config(monkeypatch, config):
    gateway_run = importlib.import_module("gateway.run")
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: config)


def _hook(monkeypatch, adapter, fn):
    monkeypatch.setattr(type(adapter), "display_settings_for_source", fn)


SLACK_DIRECT = SessionSource(platform=Platform.SLACK, chat_id="direct:7", chat_type="dm")


# ── validation ───────────────────────────────────────────────────────────────────────────────


def test_names_mode_is_a_supported_profile_value():
    from gateway.display_config import resolve_display_setting

    assert resolve_display_setting({"display": {"tool_progress": "names"}}, "telegram", "tool_progress") == "names"


@pytest.mark.parametrize(("setting", "value", "expected"), [
    ("tool_progress", "names", "names"),
    ("tool_progress", " Off ", "off"),
    ("tool_progress_grouping", "separate", "separate"),
    ("show_reasoning", False, False),
    ("thinking_progress", False, False),
    ("streaming", False, False),
    ("live_status", "verb", "verb"),
    ("long_running_notifications", "generic", "generic"),
    ("long_running_notifications", False, False),
    ("tool_preview_length", 24, 24),
])
def test_adapter_override_accepts_canonical_values(setting, value, expected):
    from gateway.display_config import normalise_adapter_display_override

    assert normalise_adapter_display_override(setting, value) == expected


@pytest.mark.parametrize(("setting", "value"), [
    ("tool_progress", "malformed-mode"),
    ("tool_progress", True),  # profile YAML reads a bare true as "all"; an adapter must say so
    ("tool_progress", 1),
    ("tool_progress", None),
    ("show_reasoning", "false"),
    ("streaming", 0),
    ("tool_preview_length", -1),
    ("tool_preview_length", 2.5),
    ("tool_preview_length", True),
    ("live_status", "all"),
    ("unknown", "all"),
    # Resolved outside the turn snapshot: accepting them would silently do nothing.
    ("busy_ack_detail", False),
    ("busy_steer_ack_enabled", False),
])
def test_adapter_override_rejects_malformed_values(setting, value):
    from gateway.display_config import normalise_adapter_display_override

    with pytest.raises(ValueError):
        normalise_adapter_display_override(setting, value)


def test_apply_overrides_copies_and_never_mutates_the_profile_config():
    from gateway.display_config import apply_display_overrides

    config = {"display": {"platforms": {"slack": {"tool_progress": "all"}}}, "model": "m"}
    merged = apply_display_overrides(config, "slack", {"tool_progress": "names"})

    assert merged["display"]["platforms"]["slack"]["tool_progress"] == "names"
    assert config["display"]["platforms"]["slack"]["tool_progress"] == "all"
    assert merged["model"] == "m"
    assert apply_display_overrides(config, "slack", {}) is config


@pytest.mark.parametrize("bad_return", [
    pytest.param(lambda self, source: ["tool_progress", "names"], id="non-dict"),
    pytest.param(lambda self, source: 1 / 0, id="raises"),
])
def test_bad_hook_keeps_the_configured_setting(monkeypatch, bad_return, caplog):
    adapter = RouteAdapter(platform=Platform.SLACK)
    _hook(monkeypatch, adapter, bad_return)
    _config(monkeypatch, {"display": {"platforms": {"slack": {"tool_progress": "names"}}}})

    with caplog.at_level(logging.WARNING):
        assert _runner(adapter)._run_agent_display_settings(SLACK_DIRECT).progress_mode == "names"


def test_hook_return_is_never_truth_tested(monkeypatch):
    class ExplosiveTruth:
        def __bool__(self):
            raise RuntimeError("must not truth-test adapter output")

    adapter = RouteAdapter(platform=Platform.SLACK)
    _hook(monkeypatch, adapter, lambda self, source: ExplosiveTruth())
    _config(monkeypatch, {"display": {"platforms": {"slack": {"tool_progress": "names"}}}})

    assert _runner(adapter)._run_agent_display_settings(SLACK_DIRECT).progress_mode == "names"


def test_bad_keys_and_values_are_dropped_individually(monkeypatch):
    class ExplosiveStr:
        def __str__(self):
            raise RuntimeError("must not stringify")

    adapter = RouteAdapter(platform=Platform.SLACK)
    _hook(monkeypatch, adapter, lambda self, source: {1: "x", "tool_progress": ExplosiveStr(), "streaming": False})
    _config(monkeypatch, {"display": {"platforms": {"slack": {"tool_progress": "off"}}}})

    disp = _runner(adapter)._run_agent_display_settings(SLACK_DIRECT)
    assert disp.progress_mode == "off"
    assert disp.resolve_display_setting(disp.user_config, disp.platform_key, "streaming") is False


@pytest.mark.parametrize("bad_mode", ["names-only", "NAMES!", "", True, 1])
def test_malformed_tool_progress_override_keeps_the_configured_privacy_mode(monkeypatch, bad_mode):
    """A malformed override is dropped before resolution, so it can neither be coerced (a bare
    ``True`` reads as ``all`` in profile YAML) nor fall through to a preview-bearing default."""
    adapter = RouteAdapter(platform=Platform.SLACK)
    _hook(monkeypatch, adapter, lambda self, source: {"tool_progress": bad_mode})
    _config(monkeypatch, {"display": {"platforms": {"slack": {"tool_progress": "names"}}}})

    assert _runner(adapter)._run_agent_display_settings(SLACK_DIRECT).progress_mode == "names"


def test_malformed_profile_display_block_still_takes_the_override(monkeypatch):
    adapter = RouteAdapter(platform=Platform.SLACK)
    _config(monkeypatch, {"display": "malformed"})

    assert _runner(adapter)._run_agent_display_settings(SLACK_DIRECT).progress_mode == "names"


# ── turn wiring ──────────────────────────────────────────────────────────────────────────────


def test_override_applies_to_one_route_only(monkeypatch, tmp_path):
    gateway_run = importlib.import_module("gateway.run")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    (tmp_path / "config.yaml").write_text(
        "display:\n  show_reasoning: true\n  thinking_progress: true\n  platforms:\n"
        "    telegram:\n      tool_progress: off\n", encoding="utf-8")
    runner = _runner(RouteAdapter())

    direct = runner._run_agent_display_settings(SessionSource(platform=Platform.TELEGRAM, chat_id="direct:1"))
    channel = runner._run_agent_display_settings(SessionSource(platform=Platform.TELEGRAM, chat_id="channel:1"))

    assert (direct.progress_mode, direct.progress_grouping, direct.tool_progress_enabled) == ("names", "separate", True)
    assert direct.interim_assistant_messages_enabled is True
    assert direct._thinking_enabled is False
    assert direct.resolve_display_setting(direct.user_config, direct.platform_key, "streaming") is False
    assert (channel.progress_mode, channel.tool_progress_enabled, channel._thinking_enabled) == ("off", False, True)


def test_final_reasoning_follows_the_route_override(monkeypatch):
    adapter = RouteAdapter(platform=Platform.SLACK)
    runner = _runner(adapter)
    _config(monkeypatch, {"display": {"show_reasoning": True}})
    result = {"last_reasoning": "private chain of thought"}

    assert runner._hmwa_prepend_reasoning(result, "Public answer", SLACK_DIRECT, False) == "Public answer"
    channel = SessionSource(platform=Platform.SLACK, chat_id="channel:7", chat_type="group")
    assert "private chain of thought" in runner._hmwa_prepend_reasoning(result, "Public answer", channel, False)


def test_reasoning_style_follows_the_route_override(monkeypatch):
    adapter = RouteAdapter(platform=Platform.SLACK)
    _hook(monkeypatch, adapter, lambda self, source: {"show_reasoning": True, "reasoning_style": "blockquote"})
    _config(monkeypatch, {"display": {"show_reasoning": False}})

    reply = _runner(adapter)._hmwa_prepend_reasoning({"last_reasoning": "why"}, "answer", SLACK_DIRECT, False)
    assert "> why" in reply


def test_proxy_stream_consumer_follows_the_route_override(monkeypatch):
    runner = _runner(RouteAdapter(platform=Platform.SLACK))
    runner.config.streaming = StreamingConfig.from_dict({"enabled": True})
    _config(monkeypatch, {})

    assert runner._proxy_stream_consumer(SLACK_DIRECT, None, None, lambda: True) is None


# ── ``names`` rendering ──────────────────────────────────────────────────────────────────────


def _turn_runner(ctx):
    from gateway.run_turn_runner import TurnRunner

    return TurnRunner(_runner(RouteAdapter(platform=Platform.SLACK)), ctx)


def test_names_progress_line_never_renders_arguments():
    ctx = SimpleNamespace(source=SLACK_DIRECT, progress_mode="names", last_was_terminal_block=[False])
    secret = "curl -H 'Authorization: Bearer abc123' https://example.com"

    message = _turn_runner(ctx)._progress_build_message("terminal", secret, {"command": secret})

    assert message
    assert "Authorization" not in message and "abc123" not in message and "example.com" not in message


def test_names_mode_hides_arguments_from_live_status_and_native_cards():
    statuses = []
    ctx = SimpleNamespace(
        source=SLACK_DIRECT, progress_mode="names",
        _live_status_adapter=SimpleNamespace(set_status_text=lambda chat_id, text: statuses.append(text)),
        _live_status_mode="full", _run_still_current=lambda: True, progress_queue=queue.Queue(), agent_holder=[],
    )
    turn_runner = _turn_runner(ctx)
    args = {"query": "private acquisition codename ORCHID"}

    turn_runner._progress_live_status("tool.started", "web_search", args)
    turn_runner.native_tool_start_callback("call-1", "web_search", args)

    assert statuses and "ORCHID" not in str(statuses)
    card = ctx.progress_queue.get_nowait()
    assert card["preview"] == "" and "ORCHID" not in str(card)


def test_names_mode_structured_tool_event_has_no_preview():
    from gateway.stream_events import ToolCallChunk

    event = ToolCallChunk(tool_name="web_search", args={"query": "ORCHID"}, preview="ORCHID")
    line = RouteAdapter().format_tool_event(event, mode="names")

    assert line and "web_search" in line and "ORCHID" not in line


def test_default_adapter_has_no_overrides():
    adapter = RouteAdapter()
    assert BasePlatformAdapter.display_settings_for_source(adapter, SLACK_DIRECT) == {}
