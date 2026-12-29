"""WhatsApp group messages are authorized by the group allowlist, not only by the DM allowlist.

The bridge admits a group when its JID is on ``WHATSAPP_GROUP_ALLOWED_USERS``. Core's chat-scoped
grant (``GatewayAuthorizationMixin._chat_scoped_grant``) only fires for an env name the platform
*declares* (``PlatformEntry.group_allowed_chats_env``, else the bundled ``gateway_env.AUTHZ``).
Telegram and the other group-capable bundled platforms declared one; WhatsApp did not, so a group
member who was not also on ``WHATSAPP_ALLOWED_USERS`` was refused as "Unauthorized user" although
the bridge had already delivered the message.
"""

import pytest

from gateway import authz_mixin
from gateway.authz_mixin import GatewayAuthorizationMixin
from gateway.config import Platform
from gateway.platform_env import authz_field
from gateway.session import SessionSource

GROUP = "120363001234567890@g.us"
OTHER_GROUP = "120363009999999999@g.us"


class _GrantProbe(GatewayAuthorizationMixin):
    """The mixin alone: no GatewayRunner import, so the grant stays a unit under test."""

    def _adapter_extra_for_source(self, source):
        return {}

    def _adapter_flag(self, *args, **kwargs):
        return False


@pytest.fixture(autouse=True)
def _isolate_grant(monkeypatch):
    # Plugin discovery reads the operator's real hermes home; the grant itself does not need it.
    monkeypatch.setattr(authz_mixin, "_registry_entry", lambda platform: None)
    for var in ("WHATSAPP_GROUP_ALLOWED_USERS", "WHATSAPP_GROUP_ALLOW_FROM",
                "WHATSAPP_ALLOWED_USERS", "GATEWAY_ALLOWED_USERS"):
        monkeypatch.delenv(var, raising=False)


def _grant(chat_id=GROUP):
    source = SessionSource(platform=Platform.WHATSAPP, chat_id=chat_id, chat_type="group",
                           user_id="905000000001", user_name="member")
    return _GrantProbe()._chat_scoped_grant(source, None, True, False)


def test_whatsapp_declares_the_group_allowlist_env():
    """The declaration itself is the fix: an undeclared env name is never read by the grant."""
    assert authz_field("whatsapp", "group_allowed_chats_env") == "WHATSAPP_GROUP_ALLOWED_USERS"


def test_group_on_the_allowlist_is_granted_without_a_dm_allowlist_entry(monkeypatch):
    monkeypatch.setenv("WHATSAPP_GROUP_ALLOWED_USERS", GROUP)
    assert _grant() is True


def test_group_outside_the_allowlist_is_not_granted(monkeypatch):
    monkeypatch.setenv("WHATSAPP_GROUP_ALLOWED_USERS", GROUP)
    assert _grant(OTHER_GROUP) is False


def test_without_the_env_nothing_is_granted():
    assert _grant() is False
