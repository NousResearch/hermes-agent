"""Security tests for WhatsApp self-chat plus explicitly allowlisted DMs."""

from gateway.config import Platform, PlatformConfig
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter


def _make_adapter(dm_policy="pairing", allow_from=None,
                  group_policy="pairing", group_allow_from=None):
    adapter = object.__new__(WhatsAppAdapter)
    adapter.platform = Platform.WHATSAPP
    adapter.config = PlatformConfig(enabled=True, extra={})
    adapter._dm_policy = dm_policy
    adapter._allow_from = set(allow_from or [])
    adapter._group_policy = group_policy
    adapter._group_allow_from = set(group_allow_from or [])
    adapter._mention_patterns = []
    adapter._reply_prefix = None
    adapter._free_response_chats = set()
    adapter._whatsapp_free_response_chats = lambda: set()
    return adapter


def _dm(sender="15551234567@s.whatsapp.net", **overrides):
    data = {
        "isGroup": False,
        "chatId": sender,
        "senderId": sender,
        "from": sender,
        "body": "Hello",
        "botIds": [],
        "mentionedIds": [],
    }
    data.update(overrides)
    return data


def test_allowlisted_contact_is_accepted_even_with_pairing_policy(monkeypatch):
    monkeypatch.setenv("WHATSAPP_MODE", "self-chat-allowlist")
    monkeypatch.setenv("WHATSAPP_ALLOW_ALL_USERS", "true")
    adapter = _make_adapter(
        dm_policy="pairing",
        allow_from=["15551234567"],
    )

    assert adapter._should_process_message(_dm()) is True


def test_unknown_contact_is_rejected_even_with_pairing_policy(monkeypatch):
    monkeypatch.setenv("WHATSAPP_MODE", "self-chat-allowlist")
    monkeypatch.setenv("WHATSAPP_ALLOW_ALL_USERS", "true")
    adapter = _make_adapter(
        dm_policy="pairing",
        allow_from=["15550000000"],
    )

    assert adapter._should_process_message(_dm()) is False


def test_wildcard_does_not_open_hybrid_mode(monkeypatch):
    monkeypatch.setenv("WHATSAPP_MODE", "self-chat-allowlist")
    adapter = _make_adapter(
        dm_policy="allowlist",
        allow_from=["*"],
    )

    assert adapter._should_process_message(_dm()) is False


def test_mixed_wildcard_does_not_open_hybrid_mode(monkeypatch):
    monkeypatch.setenv("WHATSAPP_MODE", "self-chat-allowlist")
    adapter = _make_adapter(
        dm_policy="allowlist",
        allow_from=["15551234567", "*"],
    )

    assert adapter._should_process_message(_dm()) is False

def test_empty_allowlist_rejects_external_contacts(monkeypatch):
    monkeypatch.setenv("WHATSAPP_MODE", "self-chat-allowlist")
    adapter = _make_adapter(dm_policy="pairing", allow_from=[])

    assert adapter._should_process_message(_dm()) is False


def test_groups_are_rejected_even_when_group_policy_is_open(monkeypatch):
    monkeypatch.setenv("WHATSAPP_MODE", "self-chat-allowlist")
    adapter = _make_adapter(
        dm_policy="allowlist",
        allow_from=["15551234567"],
        group_policy="open",
    )

    group = _dm(
        sender="15551234567@s.whatsapp.net",
        chatId="120363001234567890@g.us",
        isGroup=True,
    )

    assert adapter._should_process_message(group) is False


def test_verified_self_chat_does_not_require_contact_allowlist(monkeypatch):
    monkeypatch.setenv("WHATSAPP_MODE", "self-chat-allowlist")
    adapter = _make_adapter(
        dm_policy="allowlist",
        allow_from=["15550000000"],
    )

    self_chat = _dm(
        sender="15559999999@s.whatsapp.net",
        isSelfChat=True,
    )

    assert adapter._should_process_message(self_chat) is True


def test_hybrid_mode_uses_visible_hermes_reply_prefix(monkeypatch):
    monkeypatch.setenv("WHATSAPP_MODE", "self-chat-allowlist")
    adapter = _make_adapter()

    assert adapter._effective_reply_prefix() == adapter.DEFAULT_REPLY_PREFIX
