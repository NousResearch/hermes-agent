"""End-to-end behaviour contracts for Cloud account state through the gateway HTTP routes."""

from __future__ import annotations

import logging
import threading

from hermes_cli.cloud_agents.state import MachinePass
from tests.hermes_cli.test_cloud_machines import (
    INSTALL,
    TEAM_A,
    _install_login,
    _jwt,
    _machine,
    _refresh,
    gateway,
    portal,
)

__all__ = ["gateway", "portal"]


def test_two_grant_scope_refusals_keep_actions_disabled_until_a_listing_succeeds(gateway, portal):
    """After grant A is refused a machine pass, a newer grant B whose listing also fails for
    missing scope must still advertise canCreate/canConnect as False until a later grant's listing
    succeeds."""
    (http, home), (server, _url) = gateway, portal
    grant_a = _jwt({"sub": "user-1", "email": "me@example.test", "v": 1})
    grant_b = _jwt({"sub": "user-1", "email": "me@example.test", "v": 2})
    grant_c = _jwt({"sub": "user-1", "email": "me@example.test", "v": 3})

    # Grant A: listing succeeds, pass exchange refused for missing Cloud scope.
    _install_login(home, grant_a, scope="inference:invoke", grant_obtained_at="2026-01-01T00:00:00+00:00")
    server.listings[grant_a] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    server.exchange_refusal = (403, {"error": "insufficient_scope"}, None)
    _refresh(http)
    assert http.post("/api/cloud/agents/m1/token?account=user-1:o1").status_code == 403
    [card_a] = http.get("/api/cloud/machines").json()["accounts"]
    assert card_a["account"]["canCreate"] is False and card_a["account"]["canConnect"] is False
    assert card_a["errorCode"] == "cloud_scope_required"

    # Grant B: listing itself answers 403 insufficient_scope -> must stay unusable.
    _install_login(home, grant_b, scope="inference:invoke", grant_obtained_at="2026-03-01T00:00:00+00:00")
    server.listings[grant_b] = (403, {"error": "insufficient_scope", "message": "cloud_agents:manage required"})
    [card_b] = _refresh(http).json()["accounts"]
    assert card_b["account"]["canCreate"] is False and card_b["account"]["canConnect"] is False
    assert card_b["errorCode"] == "cloud_scope_required"

    # Grant C: listing succeeds and pass exchange succeeds -> actions restored.
    _install_login(home, grant_c, scope="inference:invoke cloud_agents:manage",
                   grant_obtained_at="2026-06-01T00:00:00+00:00")
    server.listings[grant_c] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    server.exchange_refusal = None
    [card_c] = _refresh(http).json()["accounts"]
    assert card_c["account"]["canCreate"] is True and card_c["account"]["canConnect"] is True
    assert card_c["errorCode"] is None
    assert http.post("/api/cloud/agents/m1/token?account=user-1:o1").status_code == 200


def test_an_in_flight_token_mint_finishing_after_sign_out_is_not_reused_after_re_sign_in(gateway, portal, monkeypatch):
    """A pass mint that was waiting on Portal when sign-out forgot the account must not populate
    the cache and be handed back after signing back in."""
    from hermes_cli.cloud_agents import portal as nous

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)

    mint_entered, release_mint = threading.Event(), threading.Event()
    real_mint = nous.mint_agent_token
    calls = 0

    def gated_mint(session, agent_id, actor_token=""):
        nonlocal calls
        calls += 1
        if calls == 1:
            mint_entered.set()
            assert release_mint.wait(15)
            return {"access_token": "stale-pass-from-before-signout", "expires_in": 300, "scope": "agent:connect"}
        return real_mint(session, agent_id, actor_token)

    monkeypatch.setattr(nous, "mint_agent_token", gated_mint)

    in_flight_tokens: list[str] = []
    worker = threading.Thread(
        target=lambda: in_flight_tokens.append(
            http.post("/api/cloud/agents/m1/token?account=user-1:o1").json()["access_token"]
        ),
        daemon=True,
    )
    worker.start()
    assert mint_entered.wait(15)

    # Sign out and let snapshot settle the disappearance (forgetting the account) before the mint lands.
    _install_login(home, None)
    assert http.get("/api/cloud/machines").json()["accounts"] == []

    release_mint.set()
    worker.join(15)
    assert in_flight_tokens == ["stale-pass-from-before-signout"]

    # Sign back in and mint again: must contact Portal for a fresh pass, never reuse the forgotten one.
    _install_login(home, INSTALL)
    _refresh(http)
    fresh = http.post("/api/cloud/agents/m1/token?account=user-1:o1").json()["access_token"]
    assert fresh != "stale-pass-from-before-signout"
    assert calls == 2


def test_an_unexpected_relist_crash_logs_and_does_not_leave_the_account_stuck_loading(gateway, portal, monkeypatch, caplog):
    """An uncaught error inside a background re-list worker is logged and clears the loading state
    so the Machines card does not stay stuck spinning."""
    from hermes_cli.cloud_agents import portal as nous

    (http, _home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)

    def boom(_session):
        raise OSError("disk full")

    monkeypatch.setattr(nous, "discover", boom)
    with caplog.at_level(logging.ERROR, logger="hermes_cli.cloud_agents.state"):
        [card] = _refresh(http).json()["accounts"]

    assert card["state"] != "loading"
    assert "Cloud re-list failed for user-1:o1" in caplog.text


def test_machine_pass_repr_hides_the_bearer_token():
    secret = "live-agent-bearer-pass-12345"
    assert secret not in repr(MachinePass(token=secret, expires_at=1234.0, scope="agent:connect"))
