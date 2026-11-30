"""The login-fill gate through the real gateway approval queue: the card carries its own wording, "Always"
becomes a time-limited grant (never a ``command_allowlist`` entry), "Session" covers this chat only."""

from __future__ import annotations

import pytest

from agent.vault_login_approval import LoginGrants
from agent.vault_store import VaultItemMeta
from gateway.platforms.base_exec_approval import ApprovalCopy
from gateway.session_context import clear_session_vars, set_session_vars
from hermes_cli.config import load_config, save_config
from tools import approval
from tools.approval_context import reset_current_session_key, set_current_session_key
from tools.vault_login_gate import login_fill_refusal

META = VaultItemMeta(id="vault_1", kind="login", label="WG", origin="https://www.wg.example",
                     created_at="2026-11-30T00:00:00+00:00", identifier_type="email", identifier="me@mail.example")
PAGE = "https://www.wg.example"


@pytest.fixture(autouse=True)
def _isolated_approval_state(monkeypatch):
    monkeypatch.setattr(approval, "_session_approved", {})
    monkeypatch.setattr(approval, "_permanent_approved", set())
    monkeypatch.setattr(approval, "_permanent_approved_by_home", {})
    monkeypatch.setattr(approval, "_permanent_baseline_by_home", {})
    cfg = load_config()
    cfg["vault"]["confirm_logins"] = ["wg.example"]
    save_config(cfg)


class _Chat:
    """A Telegram chat answering every approval card it is sent with ``choice``."""

    def __init__(self, session_key: str, choice: str):
        self.session_key, self.choice, self.cards = session_key, choice, []

    def __enter__(self):
        self._vars = set_session_vars(platform="telegram", session_key=self.session_key)
        self._key = set_current_session_key(self.session_key)
        approval.register_gateway_notify(self.session_key, self._answer)
        return self

    def __exit__(self, *exc):
        approval.unregister_gateway_notify(self.session_key)
        reset_current_session_key(self._key)
        clear_session_vars(self._vars)

    def _answer(self, data: dict) -> None:
        self.cards.append(dict(data))
        approval.resolve_gateway_approval(self.session_key, self.choice, request_id=data["request_id"])


def test_the_card_names_the_site_and_account_with_its_own_wording():
    with _Chat("tg:a", "deny") as chat:
        refusal = login_fill_refusal(META.id, META, PAGE)
    assert refusal["error_type"] == "login_declined"
    (card,) = chat.cards
    assert "wg.example" in card["command"] and "me@mail.example" in card["command"]
    assert card["allow_session"] is True and card["allow_permanent"] is True
    copy = ApprovalCopy.from_payload(card["card"])
    assert copy.header.startswith("🔐") and copy.action_labels["always"] == "✅ 30 days"


def test_always_becomes_a_grant_that_other_chats_and_headless_runs_reuse():
    with _Chat("tg:a", "always"):
        assert login_fill_refusal(META.id, META, PAGE) is None
    assert [(g.handle, g.origin) for g in LoginGrants().active()] == [(META.id, PAGE)]
    assert not any("vault-login" in key for key in load_config().get("command_allowlist") or [])
    with _Chat("tg:b", "deny") as other:
        assert login_fill_refusal(META.id, META, PAGE) is None
    assert other.cards == []


def test_session_covers_this_chat_only_and_writes_nothing():
    with _Chat("tg:a", "session") as chat:
        assert login_fill_refusal(META.id, META, PAGE) is None
        assert login_fill_refusal(META.id, META, PAGE) is None
    assert len(chat.cards) == 1 and LoginGrants().active() == []
    with _Chat("tg:b", "deny") as other:
        assert login_fill_refusal(META.id, META, PAGE)["error_type"] == "login_declined"
    assert len(other.cards) == 1
