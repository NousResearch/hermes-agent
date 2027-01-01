"""``privacy.redact_pii`` also covers the sender labels put on the messages themselves: the stored Telegram
``[name|id]`` tag (#169729) and an ID or phone number standing in for a missing display name (#161669)."""

from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, HomeChannel, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.run_inbound import GatewayInboundMixin
from gateway.session import SessionContext, SessionSource, SessionStore, _hash_sender_id, build_session_context_prompt
from tests.fixtures.storage_read import transcript_rows


def _home(path, redact):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.yaml").write_text(f"privacy:\n  redact_pii: {str(redact).lower()}\n", encoding="utf-8")
    return path


def _telegram(store=None, runner=None):
    from plugins.platforms.telegram.adapter import TelegramAdapter
    adapter = TelegramAdapter.__new__(TelegramAdapter)
    adapter._session_store, adapter.gateway_runner = store, runner
    return adapter


def _group_event(user_name, profile=None):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group", user_id="11111111",
                           user_name=user_name, profile=profile)
    return MessageEvent(text="hi all", message_type=MessageType.TEXT, source=source, message_id="7")


@pytest.mark.parametrize("name", ["Alice", None])
def test_observed_group_message_is_stored_without_the_raw_id(name, tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._hermes_home", _home(tmp_path / "home", True))
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    adapter, event = _telegram(store), _group_event(name)
    try:
        adapter._observe_unmentioned_group_message(
            SimpleNamespace(chat=SimpleNamespace(id=-100)), MessageType.TEXT, event=event)
        sid = store.get_or_create_session(adapter._telegram_group_observe_shared_source(event.source)).session_id
        rows = [r["content"] for r in transcript_rows(store.persistence, sid) if r.get("observed")]
    finally:
        store.close_all_db_handles()
    hashed = _hash_sender_id("11111111")
    assert rows == [f"[{name or hashed}|{hashed}]\nhi all"]


@pytest.mark.parametrize("launch, routed", [(False, True), (True, False)])
def test_observed_tag_follows_the_profile_that_runs_the_chat(launch, routed, tmp_path, monkeypatch):
    from hermes_constants import get_hermes_home
    monkeypatch.setattr("gateway.run._hermes_home", _home(tmp_path / "home", launch))
    _home(get_hermes_home() / "profiles" / "work", routed)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    adapter = _telegram(runner=runner)
    text = adapter._telegram_group_observe_attributed_text(_group_event("Alice", profile="work"))
    assert ("11111111" in text) is not routed
    # A profile this gateway does not serve must not raise here: dispatch answers that sender.
    assert "11111111" not in adapter._telegram_group_observe_attributed_text(_group_event("Alice", profile="gone"))


@pytest.mark.parametrize("launch, routed", [("", "true"), ("true", "")])
def test_observed_tag_resolves_an_env_reference_in_the_profile_that_runs_the_chat(launch, routed, tmp_path, monkeypatch):
    from hermes_constants import get_hermes_home
    work = get_hermes_home() / "profiles" / "work"
    for home, value in ((tmp_path / "home", launch), (work, routed)):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("privacy:\n  redact_pii: ${REDACT_PII}\n", encoding="utf-8")
        (home / ".env").write_text(f"REDACT_PII={value}\n", encoding="utf-8")
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path / "home")
    monkeypatch.setenv("REDACT_PII", launch)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    text = _telegram(runner=runner)._telegram_group_observe_attributed_text(_group_event("Alice", profile="work"))
    assert ("11111111" in text) is not bool(routed)


@pytest.mark.parametrize("launch, routed", [(False, True), (True, False)])
def test_steered_label_follows_the_profile_that_runs_the_chat(launch, routed, tmp_path, monkeypatch):
    from hermes_constants import get_hermes_home
    monkeypatch.setattr("gateway.run._hermes_home", _home(tmp_path / "home", launch))
    _home(get_hermes_home() / "profiles" / "work", routed)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True, group_sessions_per_user=False)
    source = SessionSource(platform=Platform.SIGNAL, chat_id="group:1", chat_type="group", user_id=NUMBER,
                           user_name=NUMBER, profile="work")
    steered = runner._steer_text_with_origin("hi", MessageEvent(text="hi", source=source, message_id="m"))
    assert (NUMBER in steered) is not routed


NUMBER = "+491701234567"


@pytest.mark.parametrize("platform, fields, raw", [
    (Platform.SIGNAL, {"user_id": NUMBER, "user_name": NUMBER}, NUMBER),
    (Platform.WHATSAPP, {"user_id": "491701234567@s.whatsapp.net", "user_name": "491701234567"}, "491701234567"),
    (Platform.WHATSAPP, {"user_id": "99887766554433@lid", "user_name": "491701234567"}, "491701234567"),
    (Platform.BLUEBUBBLES, {"user_id": "ann@example.com", "user_name": "ann@example.com"}, "ann@example.com"),
], ids=["signal", "whatsapp-jid", "whatsapp-lid", "imessage-address"])
def test_an_id_in_the_name_slot_is_hashed_on_every_label(platform, fields, raw, tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._hermes_home", _home(tmp_path / "home", True))
    hashed = _hash_sender_id(fields["user_id"])
    # BlueBubbles addresses a chat by GUID, so the address in the name slot is not the chat ID.
    chat_id = f"iMessage;-;{raw}" if platform is Platform.BLUEBUBBLES else fields["user_id"]
    dm = SessionSource(platform=platform, chat_id=chat_id, chat_type="dm", chat_name=raw, **fields)
    prompt = build_session_context_prompt(
        SessionContext(source=dm, connected_platforms=[platform], home_channels={
            platform: HomeChannel(platform=platform, chat_id=dm.chat_id, name=raw)}), redact_pii=True)
    assert raw not in prompt and f'**User:** "{hashed}"' in prompt and f"DM with {hashed}" in prompt

    group = SessionSource(platform=platform, chat_id="1203630@g.us", chat_type="group", chat_name="1203630", **fields)
    prompt = build_session_context_prompt(
        SessionContext(source=group, connected_platforms=[platform], home_channels={}), redact_pii=True)
    assert "1203630" not in prompt
    shared = SimpleNamespace(config=SimpleNamespace(group_sessions_per_user=False, thread_sessions_per_user=False))
    event = MessageEvent(text="hi", source=group, message_id="m")
    assert GatewayInboundMixin._prefix_inbound_sender_context(shared, event, group, "hi") == f"[{hashed}] hi"  # type: ignore[arg-type]
    runner = GatewayRunner(config=GatewayConfig(group_sessions_per_user=False))
    steered = runner._steer_text_with_origin("hi", event)
    assert raw not in steered and steered.endswith(f"[{hashed}] hi")


@pytest.mark.parametrize("privacy", ["{redact_pii: false}", "true"])
def test_labels_are_unchanged_when_redaction_is_off(privacy, tmp_path, monkeypatch):
    home = _home(tmp_path / "home", False)
    (home / "config.yaml").write_text(f"privacy: {privacy}\n", encoding="utf-8")
    monkeypatch.setattr("gateway.run._hermes_home", home)
    source = SessionSource(platform=Platform.SIGNAL, chat_id="group:1", chat_type="group", user_id=NUMBER, user_name=NUMBER)
    shared = SimpleNamespace(config=SimpleNamespace(group_sessions_per_user=False, thread_sessions_per_user=False))
    event = MessageEvent(text="hi", source=source)
    assert GatewayInboundMixin._prefix_inbound_sender_context(shared, event, source, "hi") == f"[{NUMBER}] hi"  # type: ignore[arg-type]
    assert "|11111111]" in _telegram()._telegram_group_observe_attributed_text(_group_event("Alice"))


def test_a_numeric_name_that_is_no_id_stays(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._hermes_home", _home(tmp_path / "home", True))
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group", chat_name="20261229",
                           user_id="11111111", user_name="87654321")
    home = HomeChannel(platform=Platform.TELEGRAM, chat_id="-100", name=12345678)  # type: ignore[arg-type]  # YAML number
    prompt = build_session_context_prompt(SessionContext(
        source=source, connected_platforms=[], home_channels={Platform.TELEGRAM: home}), redact_pii=True)
    assert "20261229" in prompt and "87654321" in prompt and "12345678" in prompt
    phone = HomeChannel(platform=Platform.WHATSAPP, chat_id="9@lid", name=491701234567)  # type: ignore[arg-type]
    prompt = build_session_context_prompt(SessionContext(
        source=source, connected_platforms=[], home_channels={Platform.WHATSAPP: phone}), redact_pii=True)
    assert "491701234567" not in prompt
