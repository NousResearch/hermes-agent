"""How reads of the Nous account are shared: how long one is remembered, who may join one in flight, and what
ends one that something newer has overtaken. ``session.usage`` polls through these reads; see
``test_session_usage_portal_requests.py`` for the RPC and ``test_session_usage_billing_changes.py`` for what a
confirmed billing change does to them.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import json
import threading

import pytest

from agent import account_usage_nous
from hermes_cli import nous_account
from hermes_cli.nous_portal_reads import READS
from hermes_constants import get_hermes_home
from tests.agent.nous_portal_support import (
    MODES,
    PORTAL_1,
    _account,
    _credits_text,
    _fetch,
    _hand_clock,
    _live_sessions,
    _persist_login,
    _sign_in,
    _start_held_poll,
    _total,
)
from tests.agent.nous_portal_support import portal as portal  # noqa: PLC0414 -- pytest fixture import
from tests.agent.nous_portal_support import wire as wire  # noqa: PLC0414 -- pytest fixture import
from tests.agent.nous_portal_support import workers as workers  # noqa: PLC0414 -- pytest fixture import
from tests.waiting import wait_until

PORTAL_2 = "https://portal-2.example.invalid"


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


def test_session_usage_does_not_show_its_own_retry_once_a_newer_read_overtook_it(wire, monkeypatch):
    """The poll joined a read of another account, so it reads for itself. It is still a poll: what it shows is
    checked like any other poll's answer, in what is left of the one wait."""
    from hermes_cli import auth
    clock = _hand_clock(monkeypatch)
    home = get_hermes_home()
    _persist_login(home, "a")
    _fetch(10)  # the resolver now holds account A's token
    _persist_login(home, "b")
    wire.requests.clear()
    (sid,) = _live_sessions(1, monkeypatch, "account")
    waiting = _record_waiters(monkeypatch)
    budgets: list[float] = []
    real_fetch = account_usage_nous._fetch_portal_account

    def recording_fetch(timeout, **kwargs):
        budgets.append(timeout)
        return real_fetch(timeout, **kwargs)

    monkeypatch.setattr(account_usage_nous, "_fetch_portal_account", recording_fetch)
    poller, release_poll = _start_held_poll(wire)
    shown: list[str] = []
    joiner = threading.Thread(name="joiner", target=lambda: shown.append(_credits_text(sid)))
    joiner.start()
    wait_until(lambda: "joiner" in waiting, what="session.usage waits on the poll in flight")
    monkeypatch.setattr(auth, "_RESOLVE_TOKEN_CACHE", {})
    release_retry = wire.hold = threading.Event()
    release_poll.set()
    wait_until(lambda: len(wire.requests) == 2, what="the retry is on the wire, with $77.77")
    clock.now += 4
    wire.balances["b"] = 80.0
    assert _total(_fetch(10)) == 80.0
    release_retry.set()
    poller.join(10)
    joiner.join(10)
    assert "$80.00" in shown[0], shown
    assert "$77.77" not in shown[0], shown
    assert budgets == [10, 10, 6]  # the poll, its retry, and the remembered read, all in the first wait
    assert _total(_fetch(10, max_age=60)) == 80.0
    assert wire.requests == [("a", PORTAL_1), ("b", PORTAL_1), ("b", PORTAL_1)]


def test_an_explicit_fresh_read_answers_with_what_it_read(wire):
    _persist_login(get_hermes_home(), "a")
    release = wire.hold = threading.Event()
    answers: list[float] = []
    fresh = threading.Thread(target=lambda: answers.append(_total(_fetch(10))))
    fresh.start()
    wait_until(lambda: wire.requests, what="the fresh read is on the wire")
    wire.balances["a"] = 80.0
    assert _total(_fetch(10)) == 80.0
    release.set()
    fresh.join(10)
    assert answers == [30.34]
    assert _total(_fetch(10, max_age=60)) == 80.0
    assert len(wire.requests) == 2


# ── a read that something newer has overtaken ────────────────────────────────────────────────────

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
