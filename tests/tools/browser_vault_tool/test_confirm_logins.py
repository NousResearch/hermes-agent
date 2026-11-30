"""``vault.confirm_logins``: a login on a listed site is filled only after the user approves it, an earlier
approval in the session, or an unexpired grant from an "Always" answer. A refusal writes nothing and never
resolves the secret; every decision is audited without secret material."""

from __future__ import annotations

import json
from datetime import timedelta
from unittest.mock import patch

import pytest

from agent.vault_login_approval import LoginGrants
from agent.vault_store import VaultStore
from tools import browser_vault_tool
from tools.approval_prompt import ConsentAnswer

_LOGIN = {"identifier_type": "email", "identifier": "me@mail.example", "password": "pw-canary-confirm"}
_PAGE = {"success": True, "result": "https://bank.example/login"}


@pytest.fixture
def store(tmp_path):
    return VaultStore(base_dir=tmp_path / "vault")


@pytest.fixture
def login(store):
    return store.add_item(kind="login", label="Bank", origin="https://bank.example", secret=_LOGIN)


def _vault(listed, grant_days=30):
    return patch("hermes_cli.config.load_config_readonly",
                 return_value={"vault": {"confirm_logins": listed, "login_grant_days": grant_days}})


class _Fill:
    """Run fills against *store* on a bank.example page; records the secret writes the page received."""

    def __init__(self, store, session="agent:main:telegram:dm:1"):
        self.store, self.session, self.secret_exprs = store, session, []

    def __call__(self, handle, **kw):
        with patch("agent.vault_store.get_vault_store", return_value=self.store), \
             patch("tools.approval_context.get_current_session_key", return_value=self.session), \
             patch.object(browser_vault_tool, "_eval_js", return_value=_PAGE), \
             patch.object(browser_vault_tool, "_eval_js_secret",
                          side_effect=lambda t, e: self.secret_exprs.append(e) or {"success": False, "error": "stop"}):
            return json.loads(browser_vault_tool.browser_vault_fill(handle, **kw))


def _asked(*answers):
    return patch("tools.approval_prompt.request_consent", side_effect=list(answers))


def _never_asked():
    return patch("tools.approval_prompt.request_consent", side_effect=AssertionError("must not prompt"))


@pytest.mark.parametrize("verdict", ["decline", "cancel"])
def test_refused_fill_writes_nothing_and_leaks_nothing(store, login, verdict):
    fill = _Fill(store)
    with _vault(["bank.example"]), _asked(ConsentAnswer(verdict)) as ask:
        out = fill(login.id)
    assert out["success"] is False and out["error_type"] == "login_declined"
    assert fill.secret_exprs == [] and _LOGIN["password"] not in json.dumps(out)
    message = ask.call_args.args[0]
    assert "bank.example" in message and "me@mail.example" in message and "Bank" in message
    kw = ask.call_args.kwargs
    assert kw["surface"] == "vault-login" and kw["offer_scopes"] is True
    assert kw["card"]["actions"]["always"] == "✅ 30 days"


def test_unlisted_site_fills_without_asking(store, login):
    with _vault(["other.example"]), _never_asked():
        out = _Fill(store)(login.id)
    assert out.get("error_type") != "login_declined"


def test_once_covers_one_fill(store, login):
    fill = _Fill(store)
    with _vault(["bank.example"]), _asked(ConsentAnswer("accept", "once"), ConsentAnswer("decline")) as ask:
        assert fill(login.id).get("error_type") != "login_declined"
        assert fill(login.id)["error_type"] == "login_declined"
    assert ask.call_count == 2


def test_session_covers_this_session_only(store, login):
    with _vault(["bank.example"]), _asked(ConsentAnswer("accept", "session")):
        _Fill(store, session="s-1")(login.id)
    with _vault(["bank.example"]), _never_asked():
        assert _Fill(store, session="s-1")(login.id).get("error_type") != "login_declined"
    with _vault(["bank.example"]), _asked(ConsentAnswer("decline")):
        assert _Fill(store, session="s-2")(login.id)["error_type"] == "login_declined"


def test_always_grants_this_login_on_this_site_for_the_configured_days(store, login):
    with _vault(["bank.example"], grant_days=7), _asked(ConsentAnswer("accept", "always")):
        _Fill(store, session="s-1")(login.id)
    (grant,) = LoginGrants().active()
    assert (grant.handle, grant.origin, grant.label) == (login.id, "https://bank.example", "Bank")
    assert grant.expires_at - grant.granted_at == timedelta(days=7)
    # Another session, or a headless one that cannot be asked at all, fills on the grant.
    with _vault(["bank.example"]), _never_asked():
        assert _Fill(store, session="cron")(login.id).get("error_type") != "login_declined"


def test_zero_grant_days_offers_once_or_deny_only(store, login):
    with _vault(["bank.example"], grant_days=0), _asked(ConsentAnswer("decline")) as ask:
        _Fill(store)(login.id)
    assert ask.call_args.kwargs["offer_scopes"] is False


def test_save_login_fill_is_not_asked_again(store, login):
    with _vault(["*"]), _never_asked():
        out = _Fill(store)(login.id, login_approved=True)
    assert out.get("error_type") != "login_declined"


def test_unenforceable_config_refuses_instead_of_filling(store, login):
    with _vault("bank.example"), _never_asked():  # a bare string, not a list
        out = _Fill(store)(login.id)
    assert out["error_type"] == "login_approval_misconfigured" and "confirm_logins" in out["error"]


def test_decisions_are_audited_without_secrets(store, login):
    fill = _Fill(store)
    with _vault(["bank.example"]), _asked(ConsentAnswer("decline"), ConsentAnswer("accept", "always")):
        fill(login.id)
        fill(login.id)
    with _vault(["bank.example"]), _never_asked():
        fill(login.id)
    log = LoginGrants().audit_tail(10)
    assert [line["decision"] for line in log] == ["declined", "approved_always", "grant"]
    raw = json.dumps(log)
    assert _LOGIN["password"] not in raw and _LOGIN["identifier"] not in raw


def test_cards_keep_their_own_prompt_even_with_star(store):
    """``*`` is about logins: a card still goes through the payment prompt, never the login one."""
    card = {"card_number": "4111111111111111", "exp_month": "7", "exp_year": "2029", "cvc": "123",
            "cardholder_name": "A User", "billing_postal_code": "94110"}
    meta = store.add_item(kind="payment", label="Visa", origin="https://bank.example", secret=card)
    with _vault(["*"]), _never_asked(), \
         patch("tools.approval_prompt.request_elicitation_consent", return_value="decline") as ask:
        out = _Fill(store)(meta.id)
    assert out["error_type"] == "payment_declined" and ask.call_args.kwargs["surface"] == "vault-payment"
