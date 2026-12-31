"""Stand-ins for the Nous portal, shared by the ``session.usage`` read tests.

``portal`` replaces the two portal readers. ``wire`` keeps the real readers and a real login, and replaces only
the portal HTTP call. Both use ``workers``, whose teardown waits for every read a test started, so a test module
that imports either fixture imports ``workers`` too.
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from agent import account_usage_nous
from hermes_cli import nous_account, nous_portal_reads
from hermes_cli.nous_account import (
    NousPaidServiceAccessInfo,
    NousPortalAccountInfo,
    NousPortalSubscriptionInfo,
)
from hermes_cli.nous_portal_reads import READS, PortalRead
from hermes_constants import get_hermes_home
from tests.waiting import wait_until
from tui_gateway import server

_fetch = account_usage_nous._fetch_portal_account

# What ``_usage_route`` reports: a session on another provider reads with the stored token, a session on a
# Nous route reads the account.
ROUTES = {"stored": {}, "account": {"provider": "nous", "base_url": ""}}


def _sign_in(access: str) -> None:
    """The Nous login of the (sandboxed) home; a different value is a different account."""
    (get_hermes_home() / "auth.json").write_text(
        json.dumps({"version": 1, "providers": {"nous": {"access_token": access, "expires_at": "2099-01-01T00:00:00Z"}}}), encoding="utf-8")


def _account(source: str = "account_api", total: float = 30.34, logged_in: bool = True) -> NousPortalAccountInfo:
    """What the portal says about the account."""
    return NousPortalAccountInfo(
        logged_in=logged_in, source=source, fresh=True, paid_service_access=True,
        paid_service_access_info=NousPaidServiceAccessInfo(
            subscription_credits_remaining=18.0, purchased_credits_remaining=total - 18.0, total_usable_credits=total),
        subscription=NousPortalSubscriptionInfo(plan="Pro", current_period_end="2026-07-01"))


class _Portal:
    """Stand-in for the two portal reads. ``reads`` lists the mode of every read that reached it. A read
    waits on ``gate`` (when set) so a test decides when it ends; ``hang_first`` holds the first read only."""

    def __init__(self) -> None:
        self.reads: list[str] = []
        self.gate: threading.Event | None = None
        self.hang_first: threading.Event | None = None
        self.hold_later: threading.Event | None = None  # every read after the first waits on this
        self.fail_first = False  # the first read raises, after it has been held
        self.total = 30.34
        self.outcome = "account"  # account | error | none | signed_out | raise

    def reader(self, mode: str):
        def read(**_kwargs):
            self.reads.append(mode)
            position = len(self.reads)
            generation = READS.begin()
            if self.gate is not None:
                self.gate.wait(10)
            if self.hang_first is not None and position == 1:
                self.hang_first.wait(10)
            if self.hold_later is not None and position > 1:
                self.hold_later.wait(10)
            if self.outcome == "raise" or (self.fail_first and position == 1):
                raise RuntimeError("portal down")
            if self.outcome == "none":
                return None
            if self.outcome == "signed_out":
                return NousPortalAccountInfo(logged_in=False, source="none", fresh=False)
            if self.outcome == "error":
                return _account("error", self.total)
            # Like the real reader, an answered read says whose it is and is published.
            account = _account(total=self.total)
            identity = nous_account._current_account_identity()
            if identity is None:
                return account
            stamp = PortalRead(identity, mode == "stored", generation, account)
            account = replace(account, portal_read=stamp)
            READS.publish(stamp, account)
            return account
        return read

    def release(self) -> None:
        for gate in (self.gate, self.hang_first, self.hold_later):
            if gate is not None:
                gate.set()


class _Clock:
    """Replaces the module's ``time``: a monotonic clock the test moves by hand, the real wall clock."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    @staticmethod
    def time() -> float:
        return time.time()


def _hand_clock(monkeypatch) -> _Clock:
    clock = _Clock()
    for module in (account_usage_nous, nous_portal_reads):
        monkeypatch.setattr(module, "time", clock)
    return clock


@pytest.fixture
def workers(monkeypatch):
    """Every worker the module started. A test ends only when they have: a late one would leave its result to
    the next test."""
    started: list[concurrent.futures.Future] = []
    real_submit = account_usage_nous._submit

    def noting_submit(call):
        started.append(real_submit(call))
        return started[-1]

    monkeypatch.setattr(account_usage_nous, "_submit", noting_submit)
    nous_account.reset_nous_portal_account_info_cache()
    yield started
    late = concurrent.futures.wait(started, timeout=10).not_done
    nous_account.reset_nous_portal_account_info_cache()
    assert not late


@pytest.fixture
def portal(monkeypatch, workers):
    _sign_in("access-a")
    account_usage_nous._account_identity(False)  # its first call imports modules, which a short wait must not pay for
    stand_in = _Portal()
    monkeypatch.setattr("hermes_cli.nous_account.get_nous_portal_account_info", stand_in.reader("account"))
    monkeypatch.setattr("hermes_cli.nous_account.stored_token_account_info", stand_in.reader("stored"))
    yield stand_in
    stand_in.release()


def _live_sessions(count: int, monkeypatch, mode: str) -> list[str]:
    monkeypatch.setattr(server, "_usage_route", lambda _session: ROUTES[mode])  # handlers run on server's globals
    sessions = {
        f"s{i}": {"agent": None, "session_key": f"k{i}", "profile_home": None, "history": [],
                  "history_lock": threading.Lock()}
        for i in range(count)
    }
    monkeypatch.setattr(server, "_sessions", sessions)
    return list(sessions)


def _usage_rpc(sid: str) -> dict:
    reply = server._methods["session.usage"]("rid", {"session_id": sid})
    assert "result" in reply, reply
    return reply["result"]


def _credits_text(sid: str) -> str:
    return "\n".join(_usage_rpc(sid).get("credits_lines") or [])


# ── a real login and the real readers; only the portal HTTP call is stood in for ─────────────────

PORTAL_1 = "https://portal-1.example.invalid"
MODES = pytest.mark.parametrize("stored", [False, True], ids=["account", "stored"])


def _synthetic_token(user: str) -> str:
    def part(value: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()
    return f"{part({'alg': 'none'})}.{part({'sub': user, 'org_id': f'org-{user}', 'exp': time.time() + 3600})}.unsigned"


def _persist_login(home, user: str, portal_url: str = PORTAL_1) -> str:
    token = _synthetic_token(user)
    expires_at = datetime.fromtimestamp(time.time() + 3600, tz=UTC).isoformat()
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {"nous": {
        "access_token": token, "refresh_token": "", "expires_at": expires_at, "portal_base_url": portal_url,
    }}}), encoding="utf-8")
    return token


class _Wire:
    """The portal's answers: ``balances`` by user, and today's allowance on a window plan (``used_bp``, None for
    any other plan). ``hold`` keeps the next request from ending, and its answer
    is the balance from when it was sent."""

    def __init__(self) -> None:
        self.balances = {"a": 30.34, "b": 77.77}
        self.used_bp: int | None = None
        self.resets_at_ms = int(time.time() * 1000) + 3_600_000
        self.requests: list[tuple[str, str | None]] = []  # (user of the token, portal)
        self.hold: threading.Event | None = None

    def __call__(self, access_token, portal_base_url=None):
        from hermes_cli.auth_constants import _decode_jwt_claims
        user = _decode_jwt_claims(access_token)["sub"]
        total = self.balances.get(user, 1.0)
        window = None if self.used_bp is None else {"gauges": [
            {"id": "day", "scope": "all", "label": "today", "used_bp": self.used_bp, "resets_at_ms": self.resets_at_ms}]}
        hold, self.hold = self.hold, None
        self.requests.append((user, portal_base_url))
        if hold is not None:
            hold.wait(60)  # longer than any caller here waits: only the test lets it go
        return {"user": {"email": "probe@example.invalid"},
                "paid_service_access": {"allowed": True, "subscription_credits_remaining": 0.0,
                                        "effective_at_ms": 1_000 + len(self.requests),  # moves with every request
                                        "purchased_credits_remaining": total, "total_usable_credits": total},
                "subscription": {"plan": "Pro", "current_period_end": "2026-07-01"}, "usage_window": window}


@pytest.fixture
def wire(monkeypatch, tmp_path, workers):
    from hermes_cli import auth
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared-auth"))
    monkeypatch.delenv("HERMES_PORTAL_BASE_URL", raising=False)
    monkeypatch.delenv("NOUS_PORTAL_BASE_URL", raising=False)
    stand_in = _Wire()
    monkeypatch.setattr(nous_account, "_fetch_nous_account_info", stand_in)
    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE_TTL_S", 3600.0)  # a slow runner cannot outlast it
    return stand_in


def _total(account) -> float:
    return account.paid_service_access_info.total_usable_credits


def _start_held_poll(wire, *, stored: bool = False, answers: list | None = None) -> tuple[threading.Thread, threading.Event]:
    """A polling read of the current login that has been sent and not answered."""
    release = wire.hold = threading.Event()
    sent = len(wire.requests)

    def poll():
        total = _total(_fetch(10, stored_token_only=stored, max_age=60))
        if answers is not None:
            answers.append(total)

    poller = threading.Thread(name="poller", target=poll)
    poller.start()
    wait_until(lambda: len(wire.requests) > sent, what="the polling request is on the wire")
    return poller, release
