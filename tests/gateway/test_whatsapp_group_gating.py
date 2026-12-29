import json

import pytest
from unittest.mock import AsyncMock

from gateway.config import Platform, PlatformConfig, load_gateway_config


def _make_adapter(require_mention=None, mention_patterns=None, free_response_chats=None,
                  dm_policy=None, allow_from=None, group_policy=None, group_allow_from=None):
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    extra = {}
    if require_mention is not None:
        extra["require_mention"] = require_mention
    if mention_patterns is not None:
        extra["mention_patterns"] = mention_patterns
    if free_response_chats is not None:
        extra["free_response_chats"] = free_response_chats
    if dm_policy is not None:
        extra["dm_policy"] = dm_policy
    if allow_from is not None:
        extra["allow_from"] = allow_from
    if group_policy is not None:
        extra["group_policy"] = group_policy
    if group_allow_from is not None:
        extra["group_allow_from"] = group_allow_from

    adapter = object.__new__(WhatsAppAdapter)
    adapter.platform = Platform.WHATSAPP
    adapter.config = PlatformConfig(enabled=True, extra=extra)
    adapter._message_handler = AsyncMock()
    adapter._dm_policy = str(extra.get("dm_policy", "pairing")).strip().lower()
    adapter._allow_from = WhatsAppAdapter._coerce_allow_list(extra.get("allow_from"))
    adapter._group_policy = str(extra.get("group_policy", "pairing")).strip().lower()
    adapter._group_allow_from = WhatsAppAdapter._coerce_allow_list(extra.get("group_allow_from"))
    adapter._mention_patterns = adapter._compile_mention_patterns()
    adapter._free_response_chats = adapter._whatsapp_free_response_chats()
    return adapter


def _group_message(body="hello", **overrides):
    data = {
        "isGroup": True,
        "body": body,
        "chatId": "120363001234567890@g.us",
        "mentionedIds": [],
        "botIds": ["15551230000@s.whatsapp.net", "15551230000@lid"],
        "quotedParticipant": "",
    }
    data.update(overrides)
    return data


def _dm_message(body="hello", **overrides):
    data = {
        "isGroup": False,
        "body": body,
        "senderId": "6281234567890@s.whatsapp.net",
        "from": "6281234567890@s.whatsapp.net",
        "botIds": [],
        "mentionedIds": [],
    }
    data.update(overrides)
    return data


# --- Existing tests (unchanged logic, updated helper) ---


def test_group_messages_can_require_direct_trigger_via_config():
    adapter = _make_adapter(require_mention=True, group_policy="open")

    assert adapter._should_process_message(_group_message("hello everyone")) is False
    assert adapter._should_process_message(
        _group_message(
            "hi there",
            mentionedIds=["15551230000@s.whatsapp.net"],
        )
    ) is True
    assert adapter._should_process_message(
        _group_message(
            "replying",
            quotedParticipant="15551230000@lid",
        )
    ) is True
    assert adapter._should_process_message(_group_message("/status")) is True


def test_regex_mention_patterns_allow_custom_wake_words():
    adapter = _make_adapter(
        require_mention=True,
        mention_patterns=[r"^\s*chompy\b"],
        group_policy="open",
    )

    assert adapter._should_process_message(_group_message("chompy status")) is True
    assert adapter._should_process_message(_group_message("   chompy help")) is True
    assert adapter._should_process_message(_group_message("hey chompy")) is False


def test_invalid_regex_patterns_are_ignored():
    adapter = _make_adapter(
        require_mention=True,
        mention_patterns=[r"(", r"^\s*chompy\b"],
        group_policy="open",
    )

    assert adapter._should_process_message(_group_message("chompy status")) is True
    assert adapter._should_process_message(_group_message("hello everyone")) is False


def test_free_response_chats_bypass_mention_gating():
    adapter = _make_adapter(
        require_mention=True,
        free_response_chats=["120363001234567890@g.us"],
        group_policy="open",
    )

    assert adapter._should_process_message(_group_message("hello everyone")) is True


def test_blank_free_response_chats_falls_through_to_env(monkeypatch):
    """A present-but-blank ``free_response_chats: ''`` in config.yaml means unset: the env CSV applies."""
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    monkeypatch.setenv("WHATSAPP_FREE_RESPONSE_CHATS", "123@g.us")
    adapter = object.__new__(WhatsAppAdapter)
    adapter.config = PlatformConfig(enabled=True, extra={"free_response_chats": ""})
    assert adapter._whatsapp_free_response_chats() == {"123@g.us"}
    # An explicit empty list is a real "no chats" value once no explicit env is set.
    monkeypatch.setenv("WHATSAPP_FREE_RESPONSE_CHATS", "  ")
    adapter.config = PlatformConfig(enabled=True, extra={"free_response_chats": []})
    assert adapter._whatsapp_free_response_chats() == set()


def test_free_response_chats_does_not_bypass_other_groups():
    adapter = _make_adapter(
        require_mention=True,
        free_response_chats=["999999999999@g.us"],
        group_policy="open",
    )

    assert adapter._should_process_message(_group_message("hello everyone")) is False


def test_mention_stripping_removes_bot_phone_from_body():
    adapter = _make_adapter(require_mention=True)

    data = _group_message("@15551230000 what is the weather?")
    cleaned = adapter._clean_bot_mention_text(data["body"], data)
    assert "15551230000" not in cleaned
    assert "weather" in cleaned


# --- New dm_policy tests ---


def test_dm_policy_disabled_still_allows_groups():
    adapter = _make_adapter(
        dm_policy="disabled",
        require_mention=False,
        group_policy="open",
    )

    assert adapter._should_process_message(_group_message("hello")) is True


# --- New group_policy tests ---


# --- Config bridging tests ---

def test_config_bridges_whatsapp_dm_and_group_policy(monkeypatch, tmp_path):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        "whatsapp:\n"
        "  dm_policy: disabled\n"
        "  group_policy: allowlist\n"
        "  observe_unmentioned_group_messages: true\n"
        "  group_allow_from:\n"
        "    - \"120363001234567890@g.us\"\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("WHATSAPP_OBSERVE_UNMENTIONED_GROUP_MESSAGES", raising=False)
    monkeypatch.delenv("WHATSAPP_DM_POLICY", raising=False)
    monkeypatch.delenv("WHATSAPP_GROUP_POLICY", raising=False)
    monkeypatch.delenv("WHATSAPP_GROUP_ALLOWED_USERS", raising=False)

    config = load_gateway_config()

    assert config is not None
    assert config.platforms[Platform.WHATSAPP].extra["dm_policy"] == "disabled"
    assert config.platforms[Platform.WHATSAPP].extra["observe_unmentioned_group_messages"] is True
    assert config.platforms[Platform.WHATSAPP].extra["group_policy"] == "allowlist"
    assert config.platforms[Platform.WHATSAPP].extra["group_allow_from"] == ["120363001234567890@g.us"]
    assert __import__("os").environ["WHATSAPP_DM_POLICY"] == "disabled"
    assert __import__("os").environ["WHATSAPP_GROUP_POLICY"] == "allowlist"
    assert __import__("os").environ["WHATSAPP_GROUP_ALLOWED_USERS"] == "120363001234567890@g.us"


# --- Broadcast / status / newsletter pseudo-chats are always dropped ---


def test_status_broadcast_chats_are_always_dropped(monkeypatch):
    """Felipe's gateway.log showed the agent replying to status@broadcast
    (a contact's WhatsApp Story update). These pseudo-chats aren't real
    conversations and the adapter must drop them regardless of dm_policy.
    """

    # Even on the most permissive config — open DMs, no allowlist — Stories
    # and Channel posts must not reach the agent. Without the opt-in, "open" denies every DM anyway.
    monkeypatch.setenv("WHATSAPP_ALLOW_ALL_USERS", "true")
    adapter = _make_adapter(dm_policy="open")

    # Classic Story update — what Felipe was seeing in production.
    status_msg = _dm_message(
        body="[video received]",
        chatId="status@broadcast",
        senderId="34612345678@s.whatsapp.net",
    )
    assert adapter._should_process_message(status_msg) is False

    # Channel / Newsletter broadcast posts.
    newsletter_msg = _dm_message(
        body="check out our latest post",
        chatId="120363999999999999@newsletter",
        senderId="120363999999999999@newsletter",
    )
    assert adapter._should_process_message(newsletter_msg) is False


def test_broadcast_filter_runs_before_allowlist():
    """A status@broadcast message from an allowlisted sender still drops —
    we never want to reply to Stories, even from authorized contacts.
    """
    adapter = _make_adapter(
        dm_policy="allowlist",
        allow_from=["34612345678@s.whatsapp.net"],
    )

    msg = _dm_message(
        body="[image received]",
        chatId="status@broadcast",
        senderId="34612345678@s.whatsapp.net",
    )
    assert adapter._should_process_message(msg) is False




def test_device_qualified_bot_ids_match_bare_mention_and_quote_ids():
    """Baileys reports the bot's own ids as ``<user>:<device>@lid`` while inbound
    mentionedJid / quoted participant ids are bare — both must normalize equal."""
    adapter = _make_adapter(require_mention=True, group_policy="open")
    device_qualified = ["447999674698:14@s.whatsapp.net", "116342762025117:14@lid"]

    assert adapter._should_process_message(
        _group_message("hi there", botIds=device_qualified, mentionedIds=["116342762025117@lid"])
    ) is True
    assert adapter._should_process_message(
        _group_message("and this?", botIds=device_qualified, quotedParticipant="447999674698@s.whatsapp.net")
    ) is True
    assert adapter._should_process_message(_group_message("hello everyone", botIds=device_qualified)) is False


def test_bot_phone_digits_wake_only_as_a_typed_mention_token():
    """Numbers that merely contain the bot's digits (orders, invoices, emails) are not mentions."""
    adapter = _make_adapter(require_mention=True, group_policy="open")
    for body in ("Order 15551230000 is ready", "Invoice 9915551230000001", "order@15551230000.example",
                 "@15551230000abc"):
        assert adapter._should_process_message(_group_message(body)) is False, body
    for body in ("@15551230000 status", "Please (@+15551230000), help", "hi @15551230000.", "_@15551230000 help_",
                 "请@15551230000帮我看看", "Thanks.@15551230000", "@15551230000.please check"):
        assert adapter._should_process_message(_group_message(body)) is True, body


@pytest.mark.asyncio
async def test_observed_group_text_is_context_only_for_the_next_mention(tmp_path):
    from gateway.config import GatewayConfig
    from gateway.run import _build_gateway_agent_history, _wrap_current_message_with_observed_context
    from gateway.session import SessionStore
    from tests.fixtures.storage_read import transcript_rows

    adapter = _make_adapter(require_mention=True, group_policy="open")
    adapter.config.extra["observe_unmentioned_group_messages"] = True
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    adapter._session_store = store
    adapter.set_authorization_check(lambda user, kind, chat: user == "alice")
    try:
        ignored = _group_message("not authorized", senderId="blocked", senderName="Unknown", messageId="msg-x")
        assert await adapter._build_message_event(ignored) is None
        skipped = _group_message("a background remark", senderId="alice", senderName="Alice", messageId="msg-a")
        assert await adapter._build_message_event(skipped) is None
        adapter._message_handler.assert_not_awaited()
        asked = _group_message("@15551230000 please summarize", senderId="bob", senderName="Bob",
                               mentionedIds=["15551230000@s.whatsapp.net"])
        event = await adapter._build_message_event(asked)
        assert event.source.shared_session and event.source.user_id == "bob"
        sid = store.get_or_create_session(event.source).session_id
        rows = transcript_rows(store.persistence, sid)
        history, observed = _build_gateway_agent_history(rows, channel_prompt=event.channel_prompt)
        assert history == [] and "[Alice] a background remark" in observed
        assert "not authorized" not in observed
        message = _wrap_current_message_with_observed_context(event.text, observed)
        assert "context only" in message and message.endswith("please summarize")
        command = await adapter._build_message_event(_group_message("/status", senderId="bob"))
        assert command.get_command() == "status" and command.source.user_id == "bob"
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_observe_mode_respects_the_existing_group_policy_and_free_response_chats():
    adapter = _make_adapter(require_mention=True, group_policy="disabled")
    adapter.config.extra["observe_unmentioned_group_messages"] = True
    adapter._observe_group_text = AsyncMock()
    assert await adapter._build_message_event(_group_message("ignored")) is None
    adapter._group_policy = "open"
    assert await adapter._build_message_event(_group_message("ignored", chatId="status@broadcast")) is None
    adapter._observe_group_text.assert_not_awaited()
    data = _group_message("ordinary", senderId="bob")
    adapter.config.extra["free_response_chats"] = [data["chatId"]]
    event = await adapter._build_message_event(data)
    assert event.source.user_id == "bob" and not event.source.shared_session
    assert not event.channel_prompt and event.text == "ordinary"
