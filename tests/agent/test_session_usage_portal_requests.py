"""``session.usage`` must not cost one Nous portal request per call.

Each reply carries the account's credits lines, and the read behind them was always fresh
(``force_fresh=True``). A client that polls the RPC for N live sessions made N portal requests a round,
for every signed-in user. The read is now shared for a short time per account, and by callers that
arrive while it is in flight. The ``/usage`` and ``/billing`` reads still read fresh, and leave their
result for the next poll.
"""

from __future__ import annotations

import base64
import concurrent.futures
import contextvars
import io
import json
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from agent import account_usage_nous, billing_usage
from hermes_cli import nous_account, nous_billing, nous_portal_reads
from hermes_cli.nous_account import (
    NousPaidServiceAccessInfo,
    NousPortalAccountInfo,
    NousPortalSubscriptionInfo,
)
from hermes_cli.nous_portal_reads import READS, PortalRead
from hermes_constants import get_hermes_home
from tests.waiting import wait_until
from tui_gateway import launch_profile_policy as lpp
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


def _record_waiters(monkeypatch) -> list[str]:
    """Names of the threads that began to wait on a shared read, in order. A caller that joined a read in flight
    shows here the moment it blocks on it, so a test needs no guess about who has arrived."""
    waiting: list[str] = []
    real_result = concurrent.futures.Future.result

    def noting_result(self, timeout=None):
        if any(running.future is self for running in list(READS._running.values())):
            waiting.append(threading.current_thread().name)
        return real_result(self, timeout)

    monkeypatch.setattr(concurrent.futures.Future, "result", noting_result)
    return waiting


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


# ── the shared read ──────────────────────────────────────────────────────────────────────────────

def test_without_max_age_every_read_is_fresh(portal):
    _fetch(5)
    _fetch(5)
    assert portal.reads == ["account", "account"]


def test_a_read_within_max_age_is_served_again(portal):
    first = _fetch(5, max_age=60)
    assert _fetch(5, max_age=60) is first
    assert _fetch(5, max_age=60) is first
    assert portal.reads == ["account"]


def test_a_remembered_read_expires_by_the_age_each_caller_accepts(portal, monkeypatch):
    clock = _hand_clock(monkeypatch)
    first = _fetch(5, max_age=30)
    clock.now += 29
    assert _fetch(5, max_age=30) is first
    assert portal.reads == ["account"]
    clock.now += 2  # the read is 31 s old
    second = _fetch(5, max_age=30)
    assert second is not first
    assert portal.reads == ["account", "account"]
    clock.now += 20  # 20 s old: young enough for a caller that accepts 60 s, too old for one that accepts 10 s
    assert _fetch(5, max_age=60) is second
    assert portal.reads == ["account", "account"]
    assert _fetch(5, max_age=10) is not second
    assert portal.reads == ["account", "account", "account"]


def test_the_two_read_modes_do_not_share(portal):
    on_route = _fetch(5, max_age=60)
    stored = _fetch(5, stored_token_only=True, max_age=60)
    assert portal.reads == ["account", "stored"]
    assert _fetch(5, max_age=60) is on_route
    assert _fetch(5, stored_token_only=True, max_age=60) is stored
    assert portal.reads == ["account", "stored"]


def test_an_account_never_reads_another_accounts_remembered_read(portal):
    first = _fetch(5, max_age=60)
    _sign_in("access-b")
    second = _fetch(5, max_age=60)
    assert second is not first
    assert portal.reads == ["account", "account"]
    _sign_in("access-a")
    assert _fetch(5, max_age=60) is first  # account A is still remembered
    assert portal.reads == ["account", "account"]


def test_a_login_that_does_not_say_who_it_is_is_never_remembered(portal):
    _sign_in("")
    _fetch(5, max_age=60)
    _fetch(5, max_age=60)
    assert portal.reads == ["account", "account"]


def test_the_remembered_reads_stay_bounded_and_the_oldest_goes_first(portal):
    limit = READS.max_accounts
    for number in range(limit + 1):
        _sign_in(f"access-{number}")
        _fetch(5, max_age=60)
    assert len(portal.reads) == limit + 1
    _sign_in(f"access-{limit}")  # the newest account is still remembered
    _fetch(5, max_age=60)
    assert len(portal.reads) == limit + 1
    _sign_in("access-0")  # the oldest was dropped to make room
    _fetch(5, max_age=60)
    assert len(portal.reads) == limit + 2
    assert len(READS._accounts) == limit


@pytest.mark.parametrize(("outcome", "stored"), [("raise", False), ("error", False), ("signed_out", False), ("none", True)])
def test_a_failed_or_empty_read_is_not_remembered(portal, outcome, stored):
    mode = "stored" if stored else "account"
    portal.outcome = outcome
    for _attempt in range(2):
        try:
            _fetch(5, stored_token_only=stored, max_age=60)
        except RuntimeError:
            pass
    assert portal.reads == [mode, mode]
    portal.outcome = "account"  # the portal is back: one read, then remembered
    good = _fetch(5, stored_token_only=stored, max_age=60)
    assert _fetch(5, stored_token_only=stored, max_age=60) is good
    assert portal.reads == [mode, mode, mode]


@pytest.mark.parametrize("outcome", ["account", "error"])  # an outage must not turn one request into eight
def test_callers_that_arrive_while_a_read_is_in_flight_share_it(portal, monkeypatch, outcome):
    callers = 8
    portal.outcome = outcome
    portal.gate = threading.Event()
    waiting = _record_waiters(monkeypatch)
    results: list = []
    threads = [threading.Thread(target=lambda: results.append(_fetch(10, max_age=60))) for _ in range(callers)]
    for thread in threads:
        thread.start()
    wait_until(lambda: len(waiting) >= callers, what="every caller waits on a read")
    portal.gate.set()  # the one read ends only after every caller has asked for it
    for thread in threads:
        thread.join(10)
    assert portal.reads == ["account"]
    assert len(results) == callers
    assert len({id(account) for account in results}) == 1


def test_a_caller_that_gives_up_leaves_the_read_running_for_the_next_one(portal, monkeypatch):
    _hand_clock(monkeypatch)  # the read never ages past what a caller waits
    portal.gate = threading.Event()
    for _caller in range(2):
        with pytest.raises(concurrent.futures.TimeoutError):
            _fetch(0.5, max_age=60)
    wait_until(lambda: portal.reads, what="the read has started")
    assert portal.reads == ["account"]  # the second caller joined the read that was still running
    portal.gate.set()  # the read ends after both callers gave up on it
    late = _fetch(10, max_age=60)  # joins it, or takes what it left behind
    assert _fetch(10, max_age=60) is late
    assert portal.reads == ["account"]


def test_a_shared_read_runs_in_the_first_callers_context(monkeypatch, portal):
    marker = contextvars.ContextVar("portal_memo_test_marker", default="unset")
    seen: list[str] = []

    def probing_read(**_kwargs):
        seen.append(marker.get())
        return _account()

    monkeypatch.setattr("hermes_cli.nous_account.get_nous_portal_account_info", probing_read)
    reset = marker.set("profile-scope")
    try:
        _fetch(5, max_age=60)
    finally:
        marker.reset(reset)
    assert seen == ["profile-scope"]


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


def _credits_text(sid: str) -> str:
    return "\n".join(_usage_rpc(sid).get("credits_lines") or [])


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


def test_a_caller_that_joined_a_read_that_ended_on_another_account_reads_for_itself(portal, monkeypatch):
    portal.gate = threading.Event()
    waiting = _record_waiters(monkeypatch)
    results: dict[str, object] = {}
    owner = threading.Thread(name="owner", target=lambda: results.update(owner=_fetch(10, max_age=60)))
    owner.start()
    wait_until(lambda: "owner" in waiting and portal.reads, what="the owner's read is in flight")
    joiner = threading.Thread(name="joiner", target=lambda: results.update(joiner=_fetch(10, max_age=60)))
    joiner.start()
    wait_until(lambda: "joiner" in waiting, what="the joiner waits on the owner's read")
    _sign_in("access-b")  # the login changes while the read is in flight
    portal.gate.set()
    owner.join(10)
    joiner.join(10)
    assert results["joiner"] is not results["owner"]
    assert portal.reads == ["account", "account"]


def test_a_read_that_began_longer_ago_than_the_caller_will_wait_is_not_joined(portal, monkeypatch):
    clock = _hand_clock(monkeypatch)
    portal.hang_first = threading.Event()
    with pytest.raises(concurrent.futures.TimeoutError):
        _fetch(0.5, max_age=60)  # the first read hangs
    wait_until(lambda: portal.reads, what="the first read has started")
    clock.now += 2  # it began 2 s ago, and the next caller waits 1 s at most
    assert _fetch(1, max_age=60) is not None  # the portal answers now: no wait for the stuck read
    assert portal.reads == ["account", "account"]


def test_a_stuck_read_that_ends_late_leaves_a_newer_read_in_flight(portal, monkeypatch, workers):
    clock = _hand_clock(monkeypatch)
    waiting = _record_waiters(monkeypatch)
    portal.hang_first = threading.Event()
    portal.hold_later = threading.Event()
    portal.fail_first = True
    with pytest.raises(concurrent.futures.TimeoutError):
        _fetch(0.5, max_age=60)  # the first read hangs
    wait_until(lambda: portal.reads, what="the first read has started")
    first_read = workers[-1]
    clock.now += 2  # it began 2 s ago, and the next caller waits less than that
    with pytest.raises(concurrent.futures.TimeoutError):
        _fetch(0.5, max_age=60)  # a second read starts, and is held
    wait_until(lambda: len(portal.reads) == 2, what="the second read has started")
    portal.hang_first.set()  # the stuck first read fails now, with the second still in flight
    wait_until(first_read.done, what="the first read has ended")
    fourth = threading.Thread(name="fourth", target=lambda: _fetch(10, max_age=60))
    fourth.start()
    wait_until(lambda: "fourth" in waiting, what="the fourth caller waits on a read")
    portal.hold_later.set()
    fourth.join(10)
    assert portal.reads == ["account", "account"]  # the fourth caller joined the second read


def test_a_joiner_that_reads_again_does_so_within_what_is_left_of_its_wait(portal, monkeypatch):
    clock = _hand_clock(monkeypatch)
    waiting = _record_waiters(monkeypatch)
    budgets: list[float] = []
    real_fetch = account_usage_nous._fetch_portal_account

    def recording_fetch(timeout, **kwargs):
        budgets.append(timeout)
        return real_fetch(timeout, **kwargs)

    monkeypatch.setattr(account_usage_nous, "_fetch_portal_account", recording_fetch)  # the re-read calls it by name
    portal.gate = threading.Event()
    owner = threading.Thread(name="owner", target=lambda: _fetch(10, max_age=60))
    owner.start()
    wait_until(lambda: "owner" in waiting and portal.reads, what="the owner's read is in flight")
    joiner = threading.Thread(name="joiner", target=lambda: _fetch(1.0, max_age=60))
    joiner.start()
    wait_until(lambda: "joiner" in waiting, what="the joiner waits on the owner's read")
    _sign_in("access-b")  # the read ends on another account
    clock.now += 0.9  # the joiner has used 0.9 of its 1.0 s
    portal.gate.set()
    owner.join(10)
    joiner.join(10)
    assert len(budgets) == 1  # the joiner read again
    assert budgets[0] < 0.5, budgets  # in what was left of its wait, not a new full wait


def test_a_fresh_read_never_joins_a_polling_read_in_flight(portal):
    portal.hang_first = threading.Event()
    poller = threading.Thread(name="poller", target=lambda: _fetch(10, max_age=60))
    poller.start()
    wait_until(lambda: portal.reads, what="the polling read is in flight")
    _fetch(1)  # a /usage read: its own request, not the one already running
    assert portal.reads == ["account", "account"]
    portal.hang_first.set()
    poller.join(10)


# ── a real login and the real readers; only the portal HTTP call is stood in for ─────────────────

PORTAL_1, PORTAL_2 = "https://portal-1.example.invalid", "https://portal-2.example.invalid"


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
    """The portal's answers: ``balances`` by user. ``hold`` keeps the next request from ending, and its answer
    is the balance from when it was sent."""

    def __init__(self) -> None:
        self.balances = {"a": 30.34, "b": 77.77}
        self.requests: list[tuple[str, str | None]] = []  # (user of the token, portal)
        self.hold: threading.Event | None = None

    def __call__(self, access_token, portal_base_url=None):
        from hermes_cli.auth_constants import _decode_jwt_claims
        user = _decode_jwt_claims(access_token)["sub"]
        total = self.balances.get(user, 1.0)
        hold, self.hold = self.hold, None
        self.requests.append((user, portal_base_url))
        if hold is not None:
            hold.wait(60)  # longer than any caller here waits: only the test lets it go
        return {"user": {"email": "probe@example.invalid"},
                "paid_service_access": {"allowed": True, "subscription_credits_remaining": 0.0,
                                        "effective_at_ms": 1_000 + len(self.requests),  # moves with every request
                                        "purchased_credits_remaining": total, "total_usable_credits": total},
                "subscription": {"plan": "Pro", "current_period_end": "2026-07-01"}}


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


def test_a_slow_poll_does_not_replace_a_fresh_read_that_started_after_it(wire):
    _persist_login(get_hermes_home(), "a")
    poller, release = _start_held_poll(wire)
    wire.balances["a"] = 77.0  # a top-up lands, and the user runs /usage
    assert _total(_fetch(10)) == 77.0
    release.set()  # the poll that was sent before the top-up is answered last
    poller.join(10)
    assert _total(_fetch(10, max_age=60)) == 77.0
    assert len(wire.requests) == 2


def test_a_slow_poll_does_not_bring_back_an_account_dropped_for_room(wire, monkeypatch):
    monkeypatch.setattr(READS, "max_accounts", 1)
    home = get_hermes_home()
    _persist_login(home, "a")
    answers: list[float] = []
    poller, release = _start_held_poll(wire, answers=answers)
    wire.balances["a"] = 77.0
    assert _total(_fetch(10)) == 77.0
    _persist_login(home, "b")
    assert _total(_fetch(10, stored_token_only=True)) == 77.77  # takes the only place from account A
    _persist_login(home, "a")
    release.set()
    poller.join(10)
    assert answers == [77.0]
    assert _total(_fetch(10, max_age=60)) == 77.0
    assert len(READS._accounts) == 1


def test_a_read_is_remembered_before_its_caller_has_the_answer(wire, monkeypatch):
    remembered: list[bool] = []
    real_set_result = concurrent.futures.Future.set_result

    def noting_set_result(self, result):
        remembered.append(bool(READS._accounts))
        real_set_result(self, result)

    monkeypatch.setattr(concurrent.futures.Future, "set_result", noting_set_result)
    _persist_login(get_hermes_home(), "a")
    _fetch(10)
    assert remembered == [True]


def test_a_switched_login_is_not_served_the_read_its_cached_old_token_made(wire, monkeypatch):
    """The token resolver answers from a short cache, so right after a switch from account A to B the store says
    B while the request still carries A's token."""
    from hermes_cli import auth
    home = get_hermes_home()
    token_a = _persist_login(home, "a")
    _fetch(10)  # the resolver now holds account A's token
    _persist_login(home, "b", PORTAL_2)
    mixed = _fetch(10, max_age=60)
    assert wire.requests == [("a", PORTAL_1), ("a", PORTAL_2)]  # the switch, with the resolver still on A
    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})  # the resolver's cache lapses, inside the 30 s window
    assert _total(_fetch(10, max_age=60)) == 77.77
    assert _total(_fetch(10, max_age=60)) == 77.77  # and B's own read is shared
    assert wire.requests[2:] == [("b", PORTAL_2)]
    _persist_login(home, "a")  # A on its own portal is not served what the other portal said about A
    wire.balances["a"] = 12.0
    assert _total(_fetch(10, max_age=60)) == 30.34  # A's first read, from PORTAL_1
    # The read is named after the token and portal it used, and the name does not carry the token.
    assert mixed.portal_read.identity == nous_account._account_identity(token_a, PORTAL_2)
    assert token_a not in mixed.portal_read.identity


def test_a_caller_that_joined_a_read_made_with_a_cached_old_token_reads_for_itself(wire, monkeypatch):
    from hermes_cli import auth
    home = get_hermes_home()
    _persist_login(home, "a")
    _fetch(10)
    _persist_login(home, "b")
    wire.requests.clear()
    waiting = _record_waiters(monkeypatch)
    poller, release = _start_held_poll(wire)
    joined: list[float] = []
    joiner = threading.Thread(name="joiner", target=lambda: joined.append(_total(_fetch(10, max_age=60))))
    joiner.start()
    wait_until(lambda: "joiner" in waiting, what="the joiner waits on the poll in flight")
    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    release.set()
    poller.join(10)
    joiner.join(10)
    assert joined == [77.77]
    assert wire.requests == [("a", PORTAL_1), ("b", PORTAL_1)]


# ── a read that something newer has overtaken ────────────────────────────────────────────────────

MODES = pytest.mark.parametrize("stored", [False, True], ids=["account", "stored"])


@MODES
def test_a_newer_read_in_one_mode_ends_an_older_balance_in_the_other(wire, stored):
    _persist_login(get_hermes_home(), "a")
    assert _total(_fetch(10, stored_token_only=stored, max_age=60)) == 30.34
    wire.balances["a"] = 77.0
    newer = _fetch(10, stored_token_only=not stored)
    assert _total(newer) == 77.0
    served = _fetch(10, stored_token_only=stored, max_age=60)
    assert _total(served) == 77.0
    assert served is not newer  # read in its own mode, not copied from the other
    assert len(wire.requests) == 3


@MODES
def test_an_older_read_that_ends_late_is_not_kept_or_served_in_the_other_mode(wire, monkeypatch, stored):
    _persist_login(get_hermes_home(), "a")
    waiting = _record_waiters(monkeypatch)
    answers: list[float] = []
    poller, release = _start_held_poll(wire, stored=stored, answers=answers)
    joiner = threading.Thread(name="joiner", target=lambda: answers.append(
        _total(_fetch(10, stored_token_only=stored, max_age=60))))
    joiner.start()
    wait_until(lambda: "joiner" in waiting, what="the joiner waits on the poll in flight")
    wire.balances["a"] = 77.0
    assert _total(_fetch(10, stored_token_only=not stored)) == 77.0
    release.set()
    poller.join(10)
    joiner.join(10)
    assert answers == [77.0, 77.0]
    assert _total(_fetch(10, stored_token_only=stored, max_age=60)) == 77.0
    assert len(wire.requests) == 3  # the two overtaken callers shared one more read


def test_pollers_in_both_modes_settle_after_one_read_each_when_the_balance_moves(wire):
    _persist_login(get_hermes_home(), "a")

    def poll_both() -> set[float]:
        return {_total(_fetch(10, stored_token_only=stored, max_age=60)) for stored in [False, True] * 10}

    assert poll_both() == {30.34}
    assert len(wire.requests) == 2
    wire.balances["a"] = 77.0
    _fetch(10)
    assert poll_both() == {77.0}
    assert len(wire.requests) == 4


@MODES
def test_a_direct_account_read_supersedes_what_pollers_are_served(wire, stored):
    """The billing-error message, the plan sync and the session seed read the account without this module."""
    _persist_login(get_hermes_home(), "a")
    assert _total(_fetch(10, stored_token_only=stored, max_age=60)) == 30.34
    wire.balances["a"] = 0.0
    nous_account.get_nous_portal_account_info(force_fresh=True)
    assert _total(_fetch(10, stored_token_only=stored, max_age=60)) == 0.0


@pytest.fixture
def billing(wire, monkeypatch):
    """The real billing client on a stand-in wire: each reply is the JSON body given to ``answer``."""
    reply: dict = {}

    def open_url(request, **_kwargs):
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(nous_billing, "open_credentialed_url", open_url)
    monkeypatch.setattr(nous_billing, "_token_cache", {})
    _persist_login(get_hermes_home(), "a")

    def rpc(method: str, params: dict, answer: dict) -> None:
        reply.clear()
        reply.update(answer)
        assert server._methods[method]("rid", params)["result"]["ok"] is True

    return rpc


_UPGRADE = ("subscription.upgrade", {"subscription_type_id": "plus"})
_CHARGE = ("billing.charge_status", {"charge_id": "c1"})
CONFIRMED = {
    "settled charge": (*_CHARGE, {"status": "settled", "amountUsd": 50}),
    "upgrade": (*_UPGRADE, {"status": "upgraded"}),
    "keep going": ("billing.keep_going_on_credits", {"enabled": False}, {}),
}


@pytest.mark.parametrize("change", CONFIRMED)
@MODES
def test_session_usage_shows_a_confirmed_account_change_at_once(wire, billing, monkeypatch, stored, change):
    (sid,) = _live_sessions(1, monkeypatch, "stored" if stored else "account")
    assert "$30.34" in _credits_text(sid)
    wire.balances["a"] = 80.34
    billing(*CONFIRMED[change])
    assert "$80.34" in _credits_text(sid)


@pytest.mark.parametrize("change", [*CONFIRMED, "reset"])
@MODES
def test_a_poll_in_flight_at_a_confirmed_change_does_not_bring_the_old_balance_back(
        wire, billing, monkeypatch, stored, change):
    answers: list[float] = []
    poller, release = _start_held_poll(wire, stored=stored, answers=answers)
    wire.balances["a"] = 80.34
    if change == "reset":
        nous_account.reset_nous_portal_account_info_cache()
    else:
        billing(*CONFIRMED[change])
    release.set()  # no read has been sent since the change, so only the change itself can rule this one out
    poller.join(10)
    assert answers == [80.34]
    assert _total(_fetch(10, stored_token_only=stored, max_age=60)) == 80.34
    assert len(wire.requests) == 2


def test_a_poll_after_a_confirmed_change_does_not_wait_for_a_read_from_before_it(wire, billing):
    poller, release = _start_held_poll(wire)
    wire.balances["a"] = 80.34
    billing(*CONFIRMED["settled charge"])
    try:
        assert _total(_fetch(5, max_age=60)) == 80.34  # the older read is still unanswered
    finally:
        release.set()
        poller.join(10)


@MODES
def test_session_usage_does_not_wait_for_a_read_that_a_newer_one_overtook(wire, monkeypatch, stored):
    """The older read can stay unanswered for longer than the caller waits, and then no balance is shown."""
    _persist_login(get_hermes_home(), "a")
    (sid,) = _live_sessions(1, monkeypatch, "stored" if stored else "account")
    poller, release = _start_held_poll(wire, stored=stored)
    try:
        wire.balances["a"] = 80.34
        _fetch(10, stored_token_only=not stored)
        assert "$80.34" in _credits_text(sid)  # the first read is still unanswered
        assert len(wire.requests) == 3  # read in its own mode
    finally:
        release.set()
        poller.join(10)
    assert "$80.34" in _credits_text(sid)
    assert len(wire.requests) == 3


def test_pollers_that_pass_over_an_overtaken_read_share_one_new_read(wire, monkeypatch):
    _persist_login(get_hermes_home(), "a")
    waiting = _record_waiters(monkeypatch)
    old_poller, release_old = _start_held_poll(wire, stored=True)
    answers: list[float] = []
    try:
        wire.balances["a"] = 80.34
        _fetch(10)
        new_poller, release_new = _start_held_poll(wire, stored=True, answers=answers)
        joiner = threading.Thread(name="joiner", target=lambda: answers.append(
            _total(_fetch(10, stored_token_only=True, max_age=60))))
        joiner.start()
        wait_until(lambda: "joiner" in waiting, what="the joiner waits on the new read")
        release_new.set()
        new_poller.join(10)
        joiner.join(10)
        assert answers == [80.34, 80.34]  # the old read is still unanswered
    finally:
        release_old.set()
        old_poller.join(10)
    assert len(wire.requests) == 3


@pytest.mark.parametrize("change", ["settled charge", "reset", None])
def test_a_direct_read_that_ends_late_does_not_bring_the_old_account_snapshot_back(wire, billing, change):
    """The pickers and the plan sync read the account snapshot, not what ``session.usage`` shares."""
    answers: list[float] = []
    release = wire.hold = threading.Event()
    older = threading.Thread(target=lambda: answers.append(
        _total(nous_account.get_nous_portal_account_info(force_fresh=True))))
    older.start()
    wait_until(lambda: wire.requests, what="the older read is on the wire")
    wire.balances["a"] = 80.34
    if change == "reset":
        nous_account.reset_nous_portal_account_info_cache()
    elif change:
        billing(*CONFIRMED[change])
    newer = nous_account.get_nous_portal_account_info(force_fresh=True)
    release.set()
    older.join(10)
    assert answers == [30.34]  # its own caller asked before the change
    assert nous_account.cached_nous_portal_account_info() is newer
    assert nous_account.cached_nous_portal_account_info(any_age=True) is newer


def test_a_direct_read_from_before_a_reset_leaves_no_account_snapshot(wire):
    _persist_login(get_hermes_home(), "a")
    release = wire.hold = threading.Event()
    older = threading.Thread(target=lambda: nous_account.get_nous_portal_account_info(force_fresh=True))
    older.start()
    wait_until(lambda: wire.requests, what="the older read is on the wire")
    nous_account.reset_nous_portal_account_info_cache()
    release.set()
    older.join(10)
    assert nous_account.cached_nous_portal_account_info(any_age=True) is None


def test_an_older_read_that_agrees_does_not_replace_the_newer_account_snapshot(wire):
    _persist_login(get_hermes_home(), "a")
    poller, release = _start_held_poll(wire)
    newer = nous_account.get_nous_portal_account_info(force_fresh=True)
    release.set()
    poller.join(10)
    assert nous_account.cached_nous_portal_account_info() is newer


@pytest.mark.parametrize("overtaken_by", ["settled charge", "stored read"])
def test_an_overtaken_account_snapshot_is_served_only_for_the_plans_shape(wire, billing, overtaken_by):
    old = nous_account.get_nous_portal_account_info(force_fresh=True)
    assert nous_account.cached_nous_portal_account_info() is old
    wire.balances["a"] = 80.34
    if overtaken_by == "stored read":
        nous_account.stored_token_account_info()
    else:
        billing(*CONFIRMED[overtaken_by])
    assert nous_account.cached_nous_portal_account_info() is None
    assert nous_account.cached_nous_portal_account_info(any_age=True) is old


@pytest.mark.parametrize(("method", "params", "answer"), [
    (*_CHARGE, {"status": "pending"}),  # the charge poll loop asks every 2 s
    (*_CHARGE, {"status": "failed"}),
    (*_UPGRADE, {"status": "requires_action"}),
    (*_UPGRADE, {"status": "payment_failed"}),
])
def test_a_change_the_portal_did_not_make_keeps_the_shared_read(wire, billing, method, params, answer):
    first = _fetch(10, max_age=60)
    billing(method, params, answer)
    assert _fetch(10, max_age=60) is first


# ── the caller's timeout ─────────────────────────────────────────────────────────────────────────

def test_a_poll_does_not_wait_past_its_timeout_for_the_config_lock(wire):
    """Whether a guest may use the login is a config setting, and a settings save can hold the config lock."""
    from hermes_cli import config
    from hermes_cli.anon_auth import ANON_AUTH_METHOD, WELCOME_CLAIM_FLAG

    home = get_hermes_home()
    _persist_login(home, "a")
    login = json.loads((home / "auth.json").read_text(encoding="utf-8"))
    login["providers"]["nous"].update({"auth_method": ANON_AUTH_METHOD, WELCOME_CLAIM_FLAG: True})
    (home / "auth.json").write_text(json.dumps(login), encoding="utf-8")
    (home / "config.yaml").write_text("nous:\n  guest: true\n", encoding="utf-8")  # not in the config cache yet
    raised: list[BaseException] = []

    def poll():
        try:
            _fetch(0.5, max_age=60)
        except BaseException as exc:
            raised.append(exc)

    caller = threading.Thread(target=poll)
    with config._CONFIG_LOCK:
        caller.start()
        caller.join(5)
        gave_up = not caller.is_alive()
    caller.join(10)
    assert gave_up
    assert isinstance(raised[0], concurrent.futures.TimeoutError)


def test_the_read_gets_only_the_time_the_identity_lookup_left(portal, monkeypatch):
    clock = _hand_clock(monkeypatch)
    real_identity = nous_account._current_account_identity

    def slow_identity(**kwargs):
        clock.now += 0.9
        return real_identity(**kwargs)

    monkeypatch.setattr(nous_account, "_current_account_identity", slow_identity)
    waits: list[float] = []
    real_result = concurrent.futures.Future.result

    def noting_result(self, timeout=None):
        waits.append(timeout)
        return real_result(self, 10)

    monkeypatch.setattr(concurrent.futures.Future, "result", noting_result)
    portal.outcome = "error"  # an unanswered read asks for no identity of its own
    _fetch(1.0, max_age=60)
    assert waits[-1] == pytest.approx(0.1)
