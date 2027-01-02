"""Tests for the /credits command — shared view core + gateway handler.

`/credits` is the focused money surface (balance in, top-up out). These tests
exercise the surface-agnostic `build_credits_view()` core and assert the gateway
handler renders the block + tappable top-up URL + no-wait copy. The CLI panel is
a thin wrapper over the same view (interactive prompt_toolkit modal — covered by
the view-core tests plus manual verification).
"""

from __future__ import annotations

import pytest

from agent.account_usage_nous import build_credits_view
from hermes_cli.nous_account import NousPortalAccountInfo, NousPaidServiceAccessInfo

def _account(**kwargs) -> NousPortalAccountInfo:
    kwargs.setdefault("logged_in", True)
    kwargs.setdefault("source", "account_api")
    kwargs.setdefault("fresh", True)
    kwargs.setdefault("portal_base_url", "https://portal.example.test")
    return NousPortalAccountInfo(**kwargs)

@pytest.fixture
def _logged_in_account(monkeypatch):
    """Stub the auth token + account fetch so build_credits_view runs offline."""
    monkeypatch.setattr(
        "hermes_cli.auth.get_provider_auth_state",
        lambda provider: {"access_token": "tok", "portal_base_url": "https://portal.example.test"},
    )

    def _install(account):
        monkeypatch.setattr(
            "hermes_cli.nous_account.get_nous_portal_account_info",
            lambda *a, **kw: account,
        )

    return _install

# ── build_credits_view core ─────────────────────────────────────────────────

def test_view_built_with_org_pinned_url_and_identity(_logged_in_account):
    _logged_in_account(
        _account(
            org_slug="acme",
            org_name="Acme Inc",
            email="alice@example.test",
            paid_service_access=True,
            paid_service_access_info=NousPaidServiceAccessInfo(
                purchased_credits_remaining=30.0,
                total_usable_credits=30.0,
            ),
            subscription=None,
        )
    )

    view = build_credits_view()

    assert view.logged_in is True
    assert view.topup_url == "https://portal.example.test/orgs/acme/billing?topup=open"
    assert "alice@example.test" in view.identity_line and "Acme Inc" in view.identity_line
    assert view.depleted is False
    assert "$30.00" in "\n".join(view.balance_lines)

# ── gateway _handle_topup_command (the messaging billing surface) ────────────

class _FakeEvent:
    pass

def _make_gateway_stub():
    """Minimal object exposing the mixin's _handle_topup_command."""
    from gateway.slash_commands import GatewaySlashCommandsMixin

    class _Stub(GatewaySlashCommandsMixin):
        def __init__(self):
            pass

        def _profile_scope_for_source(self, source):  # the runner binds the owning profile here
            from contextlib import nullcontext
            return nullcontext()

    return _Stub()


def test_topup_reports_a_failed_account_fetch_as_unreachable_not_an_empty_balance(_logged_in_account):
    import asyncio

    from hermes_cli.nous_billing import BillingLookupFailure

    _logged_in_account(_account(source="error", fresh=False, error="HTTP Error 503: Service Unavailable",
                                failure=BillingLookupFailure.RETRYABLE))
    view = build_credits_view()
    assert view.logged_in is False and view.failure is BillingLookupFailure.RETRYABLE

    reply = asyncio.run(_make_gateway_stub()._handle_topup_command(_FakeEvent()))
    assert "billing service" in reply
    assert "balance" not in reply.lower() and "Not logged into" not in reply

# ── command registry ────────────────────────────────────────────────────────
