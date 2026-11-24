import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig, load_gateway_config
from gateway.run import GatewayRunner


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
        "  group_allow_from:\n"
        "    - \"120363001234567890@g.us\"\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("WHATSAPP_DM_POLICY", raising=False)
    monkeypatch.delenv("WHATSAPP_GROUP_POLICY", raising=False)
    monkeypatch.delenv("WHATSAPP_GROUP_ALLOWED_USERS", raising=False)

    config = load_gateway_config()

    assert config is not None
    assert config.platforms[Platform.WHATSAPP].extra["dm_policy"] == "disabled"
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


@pytest.mark.asyncio
async def test_group_reply_expectation_from_bridge_addressing_and_ambiguity():
    adapter = _make_adapter(require_mention=False, group_policy="open", mention_patterns=[r"^chompy\b"])
    cases = [
        (_group_message("@15551230000 help", mentionedIds=["15551230000@lid"]), True),
        (_group_message("help", quotedParticipant="15551230000@lid", hasQuotedMessage=True), True),
        (_group_message("chompy help"), True),
        (_group_message("/status"), True),
        (_group_message("the cake is a lie"), False),
        (_group_message("Can you help me?"), None),
        (_group_message("@447700900123 can you help?", mentionedIds=["447700900123@s.whatsapp.net"]), False),
        (_group_message("what did @447700900123 say?", mentionedIds=["447700900123@s.whatsapp.net"]), None),
        (_group_message("agreed?", quotedParticipant="447700900123@s.whatsapp.net", hasQuotedMessage=True), False),
        (_group_message("reply", hasQuotedMessage=True, quotedParticipant=""), None),
        (_group_message("side chatter", botIds=[]), None),
        ({**_dm_message("question"), "chatId": "123@s.whatsapp.net"}, True),
    ]
    for data, expected in cases:
        event = await adapter._build_message_event(data)
        assert event is not None
        assert event.reply_expected is expected, data


@pytest.mark.asyncio
async def test_merged_whatsapp_group_turn_retains_addressed_reply_expectation():
    from gateway.platforms.base import merge_pending_message_event

    adapter = _make_adapter(require_mention=False, group_policy="open")
    chatter = await adapter._build_message_event(_group_message("side chatter"))
    mention = await adapter._build_message_event(
        _group_message("@15551230000 help", mentionedIds=["15551230000@s.whatsapp.net"])
    )
    assert chatter is not None and mention is not None
    assert chatter.reply_expected is False
    pending = {"group": chatter}
    merge_pending_message_event(pending, "group", mention, merge_text=True)
    assert pending["group"].reply_expected is True

    runner = GatewayRunner(GatewayConfig())
    runner._deliver_queued_first_response = AsyncMock()
    turn_ctx = SimpleNamespace(
        session_key="group", stream_consumer_holder=[None], mute_notification_reply=False,
        persist_user_display_kind=None, reply_expected=False,
        source=pending["group"].source, _status_thread_metadata=None,
        event_message_id=None, inbound_message_id=None, run_generation=1,
    )
    result = {"final_response": "NO_REPLY", "failed": False}
    await runner._run_agent_deliver_first_response(turn_ctx, None, result, result, None)
    runner._deliver_queued_first_response.assert_not_awaited()

    turn_ctx.reply_expected = pending["group"].reply_expected
    await runner._run_agent_deliver_first_response(turn_ctx, None, result, result, None)
    assert "silence marker" in runner._deliver_queued_first_response.await_args.args[0]


@pytest.mark.parametrize(
    "media_type, body",
    [("ptt", "[ptt received]"), ("ptt", ""), ("audio", "[audio received]"), ("audio", "")],
    ids=["ptt_placeholder", "ptt_empty", "audio_placeholder", "audio_empty"],
)
def test_captionless_voice_note_keeps_the_silence_notice(media_type, body):
    """A voice note carries its words in the audio, not in the body the bridge fills with a
    placeholder. Reading that text as chatter would silence a spoken question to the bot."""
    adapter = _make_adapter(require_mention=False, mention_patterns=[], group_policy="open")

    assert adapter._reply_expected_for_message(_group_message(body, mediaType=media_type)) is None


@pytest.mark.parametrize(
    "caption, expected",
    [("thanks for the invite", False), ("can someone confirm?", None)],
    ids=["statement", "question"],
)
def test_captioned_voice_note_follows_the_text_rules(caption, expected):
    """A caption is text the rules can read, so the exemption above does not swallow it."""
    adapter = _make_adapter(require_mention=False, mention_patterns=[], group_policy="open")

    assert adapter._reply_expected_for_message(_group_message(caption, mediaType="ptt")) is expected


def test_free_response_group_chatter_is_admitted_yet_may_stay_silent():
    """The seam this fix exists for: a free-response group admits every message, and the gateway
    lets a bare silence marker stand on the ones nobody addressed to the bot."""
    from gateway.response_filters import silence_allowed

    adapter = _make_adapter(
        require_mention=True, mention_patterns=[], group_policy="open",
        free_response_chats=["120363001234567890@g.us"],
    )

    chatter = _group_message("the meeting moved to friday")
    assert adapter._should_process_message(chatter) is True
    assert adapter._reply_expected_for_message(chatter) is False
    assert silence_allowed(None, adapter._reply_expected_for_message(chatter)) is True

    addressed = _group_message("@15551230000 can you join?", mentionedIds=["15551230000@s.whatsapp.net"])
    assert adapter._should_process_message(addressed) is True
    assert adapter._reply_expected_for_message(addressed) is True
    assert silence_allowed(None, adapter._reply_expected_for_message(addressed)) is False
