"""/model and /footer report the chat's model, including channel and session overrides."""

import asyncio
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest
import hermes_yaml as yaml

from agent.i18n import t
from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore
from tests.gateway.test_telegram_model_picker import plain_keyboards
from tests.gateway.test_telegram_picker_message_binding import _adapter, _tap


def _runner():
    runner = object.__new__(GatewayRunner)
    runner.adapters = {}
    runner._voice_mode = {}
    runner._session_model_overrides = {}
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(
        enabled=True, token="***",
        channel_overrides={"777": ChannelOverride(model="pinned/lane-model")})})
    return runner


def _event(text, thread_id):
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=SessionSource(
        platform=Platform.TELEGRAM, chat_id="12345", chat_type="dm", thread_id=thread_id))


@contextmanager
def _stored_runner(home):
    runner = _runner()
    runner.session_store = SessionStore(home / "sessions", runner.config)
    try:
        yield runner
    finally:
        runner.session_store.close_all_db_handles()


def _buttons(message):
    return [button for row in message.await_args.kwargs["reply_markup"].inline_keyboard for button in row]


@pytest.fixture
def picker_adapter(request, monkeypatch):
    """Keep real PTB buttons when installed. The SDK stub discards keyboard rows."""
    from plugins.platforms.telegram import adapter

    if isinstance(adapter.InlineKeyboardMarkup, MagicMock):
        request.getfixturevalue("plain_keyboards")
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    return _adapter(42)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump({"model": {"default": "global/default-model", "provider": "openrouter"}}), encoding="utf-8")
    import gateway.run as gateway_run
    monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_id, expected, absent", [
    ("777", "pinned/lane-model", "global/default-model"),
    ("888", "global/default-model", "pinned/lane-model"),
])
async def test_model_header_reports_channel_override(home, monkeypatch, thread_id, expected, absent):
    monkeypatch.setattr("hermes_cli.model_switch.list_authenticated_providers", lambda **kw: [])
    reply = await _runner()._handle_model_command(_event("/model", thread_id))
    header = reply.splitlines()[0]
    assert expected in header and absent not in header


_ALPHA = "http://127.0.0.1:39101/v1"
_BETA = "http://127.0.0.1:39102/v1"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider, default_url, row", [
    ("deepseek", "", "deepseek"),
    ("custom:beta", "", "custom:beta"),
    ("custom", _BETA, "custom"),
    ("custom", _ALPHA, "custom"),
    ("custom", _BETA, "custom:beta"),
])
async def test_model_listing_reads_saved_pick_before_first_turn(
    home, monkeypatch, provider, default_url, row, picker_adapter,
):
    """A saved pick wins over the topic pin without new discovery or activation (#173476)."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    probe = MagicMock(return_value=["beta-only", "shared"])
    monkeypatch.setattr("hermes_cli.model_switch_providers._fetch_picker_live_models", probe)
    event = _event("/model", "777")
    config = home / "config.yaml"
    saved = {"model": "session-model", "provider": provider}
    if provider.startswith("custom"):
        saved["base_url"] = _BETA
        cfg = {"model": {"default": "global", "provider": "custom", "base_url": default_url}}
        if row == "custom:beta":
            cfg["custom_providers"] = [{"name": "beta", "base_url": _BETA, "model": "declared", "api_key": "test-key"}]
        config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    before = config.read_bytes()
    with _stored_runner(home) as first:
        key = first.session_store.get_or_create_session(event.source).session_key
        first.session_store.set_model_override(key, saved)

    with _stored_runner(home) as runner:
        reply = await runner._handle_model_command(event)
        assert saved["model"] in reply.splitlines()[0]
        assert f"`--provider {row}`{t('gateway.model.current_tag')}" in reply
        runner.adapters[Platform.TELEGRAM] = picker_adapter
        assert await runner._handle_model_command(event) is None
        sent = picker_adapter._bot.send_message
        assert saved["model"] in sent.await_args.kwargs["text"]
        assert [b.callback_data for b in _buttons(sent) if b.text.startswith("✓")] == [f"mp:{row}"]
        if default_url == _BETA and row == "custom":
            assert "beta-only" in reply and "shared" in reply
        else:
            probe.assert_not_called()
        assert config.read_bytes() == before
        assert runner._session_model_override(key) is None
        assert runner.session_store.get_model_override(key) == saved


@pytest.mark.asyncio
@pytest.mark.parametrize("choice", ["beta-only", "shared", "reset"])
async def test_saved_custom_picker_keeps_the_endpoint_behind_the_button(home, monkeypatch, choice, picker_adapter):
    """The callback only names 'custom'. It must still pick from B after the default moves to A."""
    from hermes_cli.models import cached_fetch_api_models

    catalog = {_ALPHA: ["alpha-only", "shared"], _BETA: ["beta-only", "shared", "beta-saved"]}
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "12345")
    monkeypatch.setattr("hermes_cli.models.probe_api_models", lambda key, url, **kw: {"models": catalog[url]})
    monkeypatch.setattr("hermes_cli.model_switch.resolve_display_context_length", lambda *a, **kw: 200000)
    config = home / "config.yaml"
    config.write_text(yaml.safe_dump({"model": {
        "provider": "custom", "default": "beta-default", "base_url": _BETA}}), encoding="utf-8")
    event = _event("/model", "888")
    event.source.user_id = "12345"
    with _stored_runner(home) as first:
        key = first.session_store.get_or_create_session(event.source).session_key
        await first._handle_model_command(_event("/model beta-saved --provider custom --session", "888"))
        saved = first.session_store.get_model_override(key)
        assert saved == {"model": "beta-saved", "provider": "custom", "base_url": _BETA}

    config.write_text(yaml.safe_dump({"model": {
        "provider": "custom", "default": "alpha-default", "base_url": _ALPHA, "api_key": "alpha-key"}}), encoding="utf-8")
    cached_fetch_api_models("", _BETA, fetch_models=lambda: catalog[_BETA])
    with _stored_runner(home) as runner:
        adapter = runner.adapters[Platform.TELEGRAM] = picker_adapter
        assert await runner._handle_model_command(event) is None
        assert runner._session_model_override(key) is None
        button = next(b for b in _buttons(adapter._bot.send_message) if b.text.startswith("✓"))
        assert button.callback_data == "mp:custom"
        page = _tap(42, button.callback_data)
        await adapter._handle_callback_query(page, MagicMock())
        target = "shared" if choice == "reset" else choice
        buttons = _buttons(page.callback_query.edit_message_text)
        tap = _tap(42, next(b.callback_data for b in buttons if b.text == target))
        if choice == "reset":
            await runner._handle_model_command(_event("/model reset", "888"))
        # A shared bot can render its toast in a different language from the routed reply.
        monkeypatch.setattr("plugins.platforms.telegram.adapter.t", lambda key, **kw: t(key, lang="zh", **kw))
        await adapter._handle_callback_query(tap, MagicMock())
        if choice == "reset":
            tap.callback_query.answer.assert_awaited_with(text=t("platform.telegram.picker.switch_failed", lang="zh"))
            assert runner.session_store.get_model_override(key) is None
            return
        tap.callback_query.answer.assert_awaited_with(text=t("platform.telegram.picker.switched", lang="zh"))
        assert runner.session_store.get_model_override(key) == {**saved, "model": target}
        assert runner._session_model_override(key)["api_key"] != "alpha-key"

    with _stored_runner(home) as reopened:
        model, runtime = await asyncio.to_thread(
            reopened._resolve_session_agent_runtime, source=event.source, session_key=key)
        assert (model, runtime["provider"], runtime["base_url"]) == (target, "custom", _BETA)


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_id, expected, absent", [
    ("777", "lane-model", "default-model"),
    ("888", "default-model", "lane-model"),
])
async def test_footer_preview_reports_channel_override(home, thread_id, expected, absent):
    reply = await _runner()._handle_footer_command(_event("/footer on", thread_id))
    assert expected in reply and absent not in reply


@pytest.mark.asyncio
async def test_footer_preview_prefers_session_model_override_over_channel_pin(home):
    """A session /model override outranks the channel pin for the turn, so the preview shows it."""
    runner = _runner()
    event = _event("/footer on", "777")
    runner._session_model_overrides[runner._session_key_for_source(event.source)] = {
        "model": "session/picked-model", "provider": "openrouter", "api_key": "sk-test",
        "base_url": "https://openrouter.ai/api/v1"}
    reply = await runner._handle_footer_command(event)
    assert "picked-model" in reply and "lane-model" not in reply


@pytest.mark.asyncio
async def test_model_switch_keeps_config_backed_custom_endpoint(home, monkeypatch):
    """A channel pinned to ``provider: custom`` hands switch_model the endpoint config.yaml defines."""
    (home / "config.yaml").write_text(yaml.safe_dump({"model": {
        "default": "local-model", "provider": "custom", "base_url": "http://127.0.0.1:8999/v1"}}), encoding="utf-8")
    runner = _runner()
    runner.config.platforms[Platform.TELEGRAM].channel_overrides = {
        "777": ChannelOverride(model="pinned/lane-model", provider="custom")}
    seen = {}

    async def _capture(ctx, raw_input, explicit_provider, source):
        seen.update(provider=ctx.current_provider, base_url=ctx.current_base_url, model=ctx.current_model)
        return None, "stop"
    monkeypatch.setattr(runner, "_perform_model_switch", _capture)
    await runner._handle_model_command(_event("/model other-model --provider custom", "777"))
    assert seen["model"] == "pinned/lane-model"
    assert seen["base_url"].rstrip("/") == "http://127.0.0.1:8999/v1"


@pytest.mark.asyncio
async def test_model_switch_keeps_named_custom_identity_of_channel_pin(home):
    """Two named endpoints declare ``shared-model``; the channel pins one. /model reports that named
    provider and a bare-name switch resolves to it, not an ambiguous bare ``custom`` transport."""
    (home / "config.yaml").write_text(yaml.safe_dump({
        "model": {"default": "shared-model", "provider": "custom:global-local"},
        "custom_providers": [
            {"name": "global-local", "base_url": "http://127.0.0.1:9/v1", "api_key": "k-global",
             "models": ["shared-model"]},
            {"name": "channel-local", "base_url": "http://127.0.0.1:7/v1", "api_key": "k-channel",
             "models": ["shared-model"]}]}), encoding="utf-8")
    runner = _runner()
    runner.config.platforms[Platform.TELEGRAM].channel_overrides = {
        "777": ChannelOverride(model="shared-model", provider="custom:channel-local")}
    event = _event("/model shared-model --session", "777")
    assert "custom:channel-local" in runner._format_session_info(event.source)
    reply = await runner._handle_model_command(event)
    assert "multiple configured providers" not in reply
    override = runner._session_model_overrides[runner._session_key_for_source(event.source)]
    assert (override["provider"], override["base_url"].rstrip("/")) == ("custom:channel-local", "http://127.0.0.1:7/v1")
