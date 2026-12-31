"""``session.usage`` must not cost one Nous portal request per call.

Each reply carries the account's credits lines, and the read behind them was always fresh
(``force_fresh=True``). A client that polls the RPC for N live sessions made N portal requests a round,
for every signed-in user. The read is now shared for a short time per account, and by callers that
arrive while it is in flight. The ``/usage`` and ``/billing`` reads still read fresh, and leave their
result for the next poll.
"""

from __future__ import annotations

import json
import threading

import pytest

from agent import account_usage_nous, billing_usage
from hermes_cli import nous_account
from tests.agent.nous_portal_support import (
    ROUTES,
    _credits_text,
    _fetch,
    _hand_clock,
    _live_sessions,
    _persist_login,
    _total,
    _usage_rpc,
)
from tests.agent.nous_portal_support import portal as portal  # noqa: PLC0414 -- pytest fixture import
from tests.agent.nous_portal_support import wire as wire  # noqa: PLC0414 -- pytest fixture import
from tests.agent.nous_portal_support import workers as workers  # noqa: PLC0414 -- pytest fixture import
from tests.waiting import wait_until
from tui_gateway import launch_profile_policy as lpp
from tui_gateway import server

# ── the RPC, end to end ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["stored", "account"])
def test_polling_session_usage_for_many_sessions_reads_the_portal_once(portal, monkeypatch, mode):
    sids = _live_sessions(20, monkeypatch, mode)
    for _round in range(6):  # a minute of a client that polls every 10 s
        for sid in sids:
            _usage_rpc(sid)
    assert portal.reads == [mode]


def test_a_remembered_account_gives_every_session_the_same_credits_lines(portal, monkeypatch):
    first_sid, second_sid = _live_sessions(2, monkeypatch, "account")
    first, second = _usage_rpc(first_sid), _usage_rpc(second_sid)
    assert portal.reads == ["account"]
    assert "$30.34" in "\n".join(first["credits_lines"])
    assert second["credits_lines"] == first["credits_lines"]


def test_the_usage_command_and_the_billing_reads_are_still_fresh(portal, monkeypatch):
    (sid,) = _live_sessions(1, monkeypatch, "account")
    _usage_rpc(sid)  # leaves a remembered account behind
    account_usage_nous.nous_credits_lines()
    account_usage_nous.nous_usage_lines(nous_route=True)  # the Nous section of /usage
    account_usage_nous.nous_usage_view(nous_route=True)  # what the CLI and the messaging /usage render
    account_usage_nous.build_credits_view()  # /billing topup
    billing_usage.fetch_nous_account(5)  # the billing and usage-bar views
    assert portal.reads == ["account"] * 6


def test_a_fresh_read_updates_what_pollers_are_served(portal, monkeypatch):
    (sid,) = _live_sessions(1, monkeypatch, "account")
    assert "$30.34" in "\n".join(_usage_rpc(sid)["credits_lines"])
    portal.total = 80.34  # a top-up lands, and the user runs /usage
    assert "$80.34" in "\n".join(account_usage_nous.nous_usage_lines(nous_route=True))
    assert "$80.34" in "\n".join(_usage_rpc(sid)["credits_lines"])  # the next poll does not undo it
    assert portal.reads == ["account", "account"]


def test_session_usage_serves_an_account_for_no_longer_than_its_window(portal, monkeypatch):
    clock = _hand_clock(monkeypatch)
    window = account_usage_nous.SESSION_USAGE_ACCOUNT_MAX_AGE
    # The window is what makes a polling client cheap, and it must not outlast the account cache's own TTL.
    assert 60 / window <= 2
    assert window <= nous_account._ACCOUNT_INFO_CACHE_TTL
    (sid,) = _live_sessions(1, monkeypatch, "account")
    _usage_rpc(sid)
    clock.now += window - 1
    _usage_rpc(sid)
    assert portal.reads == ["account"]
    clock.now += 2  # now older than the window
    _usage_rpc(sid)
    assert portal.reads == ["account", "account"]


# ── whose account a read is ──────────────────────────────────────────────────────────────────────

BALANCE = {"tok-a": 30.34, "tok-b": 77.77}


def _write_login(home, access: str) -> None:
    (home / "auth.json").write_text(
        json.dumps({"version": 1, "providers": {"nous": {"access_token": access, "expires_at": "2099-01-01T00:00:00Z"}}}), encoding="utf-8")


@pytest.fixture
def real_reader(monkeypatch, workers):
    """The real ``get_nous_portal_account_info``. Only the portal HTTP call and the token resolve are stood in
    for. The resolve waits on ``gate`` (a refresh that waits on the auth lock), then returns the token the
    store holds NOW, as the real one does once it has the lock."""
    state: dict = {"gate": None, "entered": 0, "http": [], "during_http": None}

    def resolve(*_args, **_kwargs):
        state["entered"] += 1
        if state["gate"] is not None:
            state["gate"].wait(10)
        from hermes_cli.auth import get_provider_auth_state
        return (get_provider_auth_state("nous") or {})["access_token"]

    def http(access_token, portal_base_url=None):
        state["http"].append(access_token)
        if state["during_http"] is not None:
            state["during_http"]()  # something happens while the request is on the wire
        total = BALANCE[access_token]
        return {"user": {"email": "probe@example.invalid"},
                "paid_service_access": {"allowed": True, "subscription_credits_remaining": 0.0,
                                        "purchased_credits_remaining": total, "total_usable_credits": total},
                "subscription": {"plan": "Pro", "current_period_end": "2026-07-01"}}

    from hermes_cli import auth
    monkeypatch.setattr(auth, "resolve_nous_access_token", resolve)
    monkeypatch.setattr(nous_account, "_fetch_nous_account_info", http)
    return state


@pytest.fixture
def two_profiles_same_account(tmp_path, monkeypatch):
    """A launch profile and ``profiles/b``, both signed in to account A, multiplexed in one gateway."""
    root = tmp_path / "hermes_home"
    profile_b = root / "profiles" / "b"
    profile_b.mkdir(parents=True)
    for home in (root, profile_b):
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
        _write_login(home, "tok-a")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_PORTAL_BASE_URL", raising=False)
    monkeypatch.setattr(server, "_hermes_home", root)
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr(lpp, "_snapshot", None)
    from agent import secret_scope
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    server._cfg_cache = server._cfg_mtime = server._cfg_path = None
    lpp.activate_multi_profile_hosting()
    monkeypatch.setattr(server, "_usage_route", lambda _session: ROUTES["account"])

    def session(home):
        return {"agent": None, "session_key": "k", "profile_home": home, "history": [],
                "history_lock": threading.Lock()}

    monkeypatch.setattr(server, "_sessions", {"sa": session(None), "sb": session(str(profile_b))})
    return root, profile_b


def test_a_login_that_changes_during_a_read_leaves_nothing_for_a_profile_on_the_old_account(
        two_profiles_same_account, real_reader):
    root, _profile_b = two_profiles_same_account
    real_reader["gate"] = threading.Event()
    owner = threading.Thread(target=lambda: _credits_text("sa"))
    owner.start()  # the launch profile, signed in to account A
    wait_until(lambda: real_reader["entered"] == 1, what="the read is waiting on the auth lock")
    _write_login(root, "tok-b")  # a login to account B on the launch profile, while the read waits
    real_reader["gate"].set()
    owner.join(10)
    assert real_reader["http"] == ["tok-b"]  # the read used account B's token
    shown = _credits_text("sb")  # profile b is still signed in to account A
    assert "$77.77" not in shown, shown
    assert "$30.34" in shown, shown


def test_a_login_that_changes_after_the_token_was_used_is_not_filed_under_the_new_account(
        two_profiles_same_account, real_reader):
    root, profile_b = two_profiles_same_account
    _write_login(profile_b, "tok-b")  # profile b is signed in to account B

    def move_login():
        real_reader["during_http"] = None
        _write_login(root, "tok-b")  # the launch profile's login moves to B while its read of account A is on the wire

    real_reader["during_http"] = move_login
    _credits_text("sa")  # the read used account A's token, and ends with the login on account B
    assert real_reader["http"] == ["tok-a"]
    shown = _credits_text("sb")  # profile b is on account B
    assert "$30.34" not in shown, shown
    assert "$77.77" in shown, shown


def test_guest_disabled_profile_cannot_reuse_a_guest_balance(wire, two_profiles_same_account):
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli.anon_auth import ANON_AUTH_METHOD, WELCOME_CLAIM_FLAG

    root, other = two_profiles_same_account
    _persist_login(root, "a")
    login = json.loads((root / "auth.json").read_text(encoding="utf-8"))
    login["providers"]["nous"].update({"auth_method": ANON_AUTH_METHOD, WELCOME_CLAIM_FLAG: True})
    for home in (root, other):
        (home / "auth.json").write_text(json.dumps(login), encoding="utf-8")
    (other / "config.yaml").write_text("nous:\n  guest: false\n", encoding="utf-8")
    with bind_profile_scope(root):
        assert _total(_fetch(5, stored_token_only=True, max_age=30)) == 30.34
    with bind_profile_scope(other):
        assert nous_account.stored_token_account_info() is None
        assert _fetch(5, stored_token_only=True, max_age=30) is None
    assert len(wire.requests) == 1
