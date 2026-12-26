"""SDK compatibility tests for ``gateway.before_text_send`` / ``pre_gateway_text_send``."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from hermes_cli import plugins, plugins_activation, plugins_dispatch
from hermes_sdk import Plugin, gateway
from hermes_sdk.hooks import Allow, BlockText, InvalidResult, OutboundText, RewriteText
from hermes_sdk.testing import FakeServices, TestHost
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_OUTBOUND_PLUGIN = """
import json
from hermes_sdk import Plugin, gateway
from hermes_sdk.hooks import Allow, BlockText, RewriteText

plugin = Plugin()
seen = []

@plugin.on(gateway.before_text_send)
def inspect_outbound(ctx, event):
    seen.append({
        "platform": event.platform,
        "session_id": event.session_id,
        "ctx_session_id": ctx.session.session_id,
        "chat_id": event.chat_id,
        "text": event.text,
        "mode": event.mode,
        "is_edit": event.is_edit,
        "finalize": event.finalize,
        "present": sorted(event.present),
        "empty_ids": sorted(event.empty_ids),
    })
    if event.text == "allow":
        return Allow()
    if event.text == "rewrite":
        return RewriteText("rewritten")
    if event.text == "block-fallback":
        return BlockText("policy fallback")
    if event.text == "block-empty":
        return BlockText()
    return None

@plugin.tool
def read_seen():
    return json.dumps(seen)
"""


class _StubAdapter(BasePlatformAdapter):  # type: ignore[misc]
    def __init__(self) -> None:
        super().__init__(PlatformConfig(enabled=True, token="test-token"), Platform.TELEGRAM)
        self.sent: list[str] = []
        self.edited: list[tuple[str, str]] = []
        self.deleted: list[tuple[str, str]] = []

    async def connect(self, *, is_reconnect: bool = False):
        return True

    async def disconnect(self):
        return None

    async def get_chat_info(self, chat_id):
        return {"name": chat_id}

    async def _record_delivery_obligation(self, *args, **kwargs):
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(content)
        return SendResult(success=True, message_id=f"sent-{len(self.sent)}")

    async def edit_message(self, chat_id, message_id, content, finalize=False, **kw):
        self.edited.append((message_id, content))
        return SendResult(success=True, message_id=message_id)

    async def delete_message(self, chat_id, message_id):
        self.deleted.append((chat_id, message_id))
        return True


def _make_event(text: str = "hi", *, session_id: str | None = None) -> MessageEvent:
    source = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="chat-99",
        chat_type="dm",
        user_id="user-1",
    )
    event = MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=source,
        message_id="in-1",
    )
    if session_id is not None:
        object.__setattr__(event, "session_id", session_id)
    return event


@pytest.fixture
def load_sdk_plugin(tmp_path, monkeypatch):
    def install(isolation: str = "in_process", **packages):
        _home_with_plugins(tmp_path, monkeypatch, packages, isolation=isolation)
        plugins.discover_plugins(force=True)
        manager = plugins.get_plugin_manager()
        assert not manager.failed_loads()
        return manager

    yield install
    plugins.get_plugin_manager().unload()


@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.asyncio
async def test_sdk_outbound_text_non_streaming(load_sdk_plugin, isolation):
    load_sdk_plugin(isolation, guard=_OUTBOUND_PLUGIN)
    adapter = _StubAdapter()
    recorded: list[SendResult] = []

    await adapter._send_final_text(
        _make_event(session_id="sess-ns"), "sk", "allow", {}, False, 0, recorded.append
    )
    await adapter._send_final_text(
        _make_event(session_id="sess-ns"), "sk", "rewrite", {}, False, 0, recorded.append
    )
    await adapter._send_final_text(
        _make_event(session_id="sess-ns"), "sk", "block-fallback", {}, False, 0, recorded.append
    )
    await adapter._send_final_text(
        _make_event(session_id="sess-ns"), "sk", "block-empty", {}, False, 0, recorded.append
    )
    await adapter._send_final_text(
        _make_event(session_id=""), "sk", "allow", {}, False, 0, recorded.append
    )

    assert adapter.sent == ["allow", "rewritten", "policy fallback", "allow"]
    assert len(recorded) == 4
    seen = json.loads(handle_function_call("read_seen", {}))
    assert [row["mode"] for row in seen] == ["non_streaming"] * 5
    assert [row["is_edit"] for row in seen] == [False] * 5
    assert [row["finalize"] for row in seen] == [True] * 5
    assert seen[0]["session_id"] == "sess-ns"
    assert seen[0]["ctx_session_id"] == "sess-ns"
    assert seen[0]["chat_id"] == "chat-99"
    assert seen[0]["empty_ids"] == []
    assert seen[4]["session_id"] is None
    assert seen[4]["empty_ids"] == ["session_id"]


@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.asyncio
async def test_sdk_outbound_text_streaming(load_sdk_plugin, isolation):
    load_sdk_plugin(isolation, guard=_OUTBOUND_PLUGIN)

    async def _run_case(text: str, *, session_id: str | None, with_preview: bool = False):
        adapter = _StubAdapter()
        consumer = GatewayStreamConsumer(
            adapter=adapter,
            chat_id="chat-99",
            config=StreamConsumerConfig(buffer_only=True),
            session_id=session_id,
        )
        if with_preview:
            consumer._preview_message_ids = {"prev-1"}
            consumer._segment_preview_message_ids = {"prev-1"}
            consumer._message_id = "prev-1"
            consumer._last_sent_text = "partial"
            consumer._already_sent = True
            consumer._final_response_sent = True
            consumer._final_content_delivered = True
        consumer.on_delta(text)
        consumer.finish()
        await consumer.run()
        return adapter, consumer

    a_allow, _ = await _run_case("allow", session_id="sess-st")
    a_rewrite, c_rewrite = await _run_case("rewrite", session_id="sess-st", with_preview=True)
    a_fallback, c_fallback = await _run_case("block-fallback", session_id="sess-st", with_preview=True)
    a_empty, c_empty = await _run_case("block-empty", session_id="sess-st", with_preview=True)
    a_empty_id, _ = await _run_case("allow", session_id="")

    assert a_allow.sent == ["allow"]
    assert a_rewrite.edited == [("prev-1", "rewritten")]
    assert c_rewrite._stream_ledger == "rewritten"
    assert a_fallback.deleted == [("chat-99", "prev-1")]
    assert a_fallback.edited == []
    assert a_fallback.sent == ["policy fallback"]
    assert c_fallback._final_response_sent is True
    assert a_empty.deleted == [("chat-99", "prev-1")]
    assert a_empty.edited == []
    assert a_empty.sent == []
    assert c_empty._accumulated == ""
    assert c_empty._message_id is None
    assert c_empty._final_response_sent is False
    assert c_empty._final_content_delivered is False
    assert a_empty_id.sent == ["allow"]

    seen = json.loads(handle_function_call("read_seen", {}))
    assert [row["mode"] for row in seen] == ["streaming"] * 5
    assert [row["is_edit"] for row in seen] == [False, True, True, True, False]
    assert [row["finalize"] for row in seen] == [True] * 5
    assert seen[0]["session_id"] == "sess-st"
    assert seen[0]["ctx_session_id"] == "sess-st"
    assert seen[0]["empty_ids"] == []
    assert seen[4]["session_id"] is None
    assert seen[4]["empty_ids"] == ["session_id"]


@pytest.mark.asyncio
async def test_async_legacy_callback_awaited_on_gateway_loop(load_sdk_plugin):
    """An async def pre_gateway_text_send callback runs on the caller's event loop."""
    manager = load_sdk_plugin("in_process")
    caller_loop = asyncio.get_running_loop()
    release = caller_loop.create_future()
    seen_loops: list[asyncio.AbstractEventLoop] = []

    async def rewrite(text):
        seen_loops.append(asyncio.get_running_loop())
        tag = await release
        return {"action": "rewrite", "text": f"{text}:{tag}"}

    manager._hooks.setdefault("pre_gateway_text_send", []).append(rewrite)
    caller_loop.call_soon(release.set_result, "from-same-loop")

    adapter = _StubAdapter()
    recorded: list[SendResult] = []
    await adapter._send_final_text(
        _make_event(session_id="sess-async"), "sk", "hello", {}, False, 0, recorded.append
    )
    assert adapter.sent == ["hello:from-same-loop"]
    assert seen_loops == [caller_loop]


@pytest.mark.asyncio
async def test_uninspectable_outbound_event_fails_open_and_warns_once(load_sdk_plugin, caplog):
    manager = load_sdk_plugin("in_process", guard=_OUTBOUND_PLUGIN)
    caplog.set_level(logging.WARNING, logger="hermes_cli.plugins")
    for _ in range(2):
        assert await manager.ainvoke_hook(
            "pre_gateway_text_send",
            platform="telegram",
            session_id="s1",
            chat_id=["not-a-string"],
            text="original",
            mode="non_streaming",
            is_edit=False,
            finalize=True,
        ) == []
    assert len([r for r in caplog.records if "pre_gateway_text_send" in r.getMessage()]) == 1


def test_testhost_fire_hook_and_lowering():
    plugin = Plugin()
    seen: list[OutboundText] = []

    @plugin.on(gateway.before_text_send)
    def handle(ctx, event):
        seen.append(event)
        if event.text == "allow":
            return Allow()
        if event.text == "rewrite":
            return RewriteText("clean")
        if event.text == "block-fallback":
            return BlockText("blocked")
        if event.text == "block-empty":
            return BlockText()
        if event.text == "bad":
            return BlockText(123)  # type: ignore[arg-type]
        return None

    def payload(text: str, session_id: str = "sess-1") -> dict[str, object]:
        return {
            "platform": "telegram",
            "session_id": session_id,
            "chat_id": "c1",
            "text": text,
            "mode": "streaming",
            "is_edit": True,
            "finalize": True,
        }

    with TestHost(plugin, services=FakeServices(session_id="sess-1")) as host:
        assert host.fire_hook(gateway.before_text_send, payload("allow")) == [{"action": "allow"}]
        assert host.fire_hook("pre_gateway_text_send", payload("rewrite")) == [
            {"action": "rewrite", "text": "clean"}
        ]
        assert host.fire_hook(gateway.before_text_send, payload("block-fallback")) == [
            {"action": "block", "text": "blocked"}
        ]
        assert host.fire_hook(gateway.before_text_send, payload("block-empty")) == [
            {"action": "block"}
        ]
        assert host.fire_hook(gateway.before_text_send, payload("none", session_id="")) == [None]
        with pytest.raises(InvalidResult):
            host.fire_hook(gateway.before_text_send, payload("bad"))

    assert seen[0].session_id == "sess-1"
    assert seen[0].empty_ids == frozenset()
    assert seen[4].session_id is None
    assert seen[4].empty_ids == frozenset({"session_id"})


def test_activation_and_timeout_classification(load_sdk_plugin):
    manager = load_sdk_plugin("in_process", guard=_OUTBOUND_PLUGIN)
    summary = plugins_activation.find_activation(
        plugins_activation.activation_summaries(manager), "guard"
    )
    assert summary is not None
    assert "pre_gateway_text_send" in summary["activated_now"]["gateway_transforms"]
    assert "pre_gateway_text_send" in plugins_dispatch._HOOK_TIMEOUT_BOUNDED_HOOKS


def test_stream_consumer_factories_forward_session_id(monkeypatch):
    import gateway.run as gateway_run
    from gateway.config import GatewayConfig, StreamingConfig
    from gateway.run_turn import GatewayTurnMixin
    from gateway.run_turn_runner import TurnRunner

    created: list[dict[str, object]] = []

    class _FakeConsumer:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.stream_deltas_enabled = False

    monkeypatch.setattr("gateway.stream_consumer.GatewayStreamConsumer", _FakeConsumer)
    monkeypatch.setattr(gateway_run, "_load_gateway_config", dict)
    runner = SimpleNamespace(
        config=GatewayConfig(streaming=StreamingConfig(enabled=True)),
        _primary_profile_name="default",
        _profile_configs={},
        _delivery_adapter_for=lambda _s: SimpleNamespace(SUPPORTS_MESSAGE_EDITING=True),
        _build_stream_consumer_config=lambda _s, cfg, _a, **_k: (
            SimpleNamespace(transport=cfg.transport),
            None,
        ),
    )
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm")
    GatewayTurnMixin._proxy_stream_consumer(
        runner, source, None, None, lambda: True, session_id="sess-proxy"
    )
    ctx = SimpleNamespace(
        mute_notification_reply=False,
        streaming_tts_consumer_holder=[None],
        user_config={},
        resolve_display_setting=lambda *_a: None,
        scheduled_heartbeat=False,
        interim_assistant_messages_enabled=False,
        source=source,
        _status_thread_metadata=None,
        progress_queue=None,
        event_message_id=None,
        _run_still_current=lambda: True,
        stream_consumer_holder=[None],
        session_id="sess-turn",
    )
    TurnRunner(runner, ctx)._setup_stream_consumer("telegram")
    assert [entry["session_id"] for entry in created] == ["sess-proxy", "sess-turn"]
