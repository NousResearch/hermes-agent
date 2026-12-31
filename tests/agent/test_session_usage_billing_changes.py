"""A confirmed billing change ends every Nous account read from before it, for the pollers of ``session.usage``
and for the account snapshot. A change the portal did not make ends none.
"""

from __future__ import annotations

import io
import json
import threading

import pytest

from hermes_cli import nous_account, nous_billing
from hermes_constants import get_hermes_home
from tests.agent.nous_portal_support import (
    MODES,
    _credits_text,
    _fetch,
    _live_sessions,
    _persist_login,
    _start_held_poll,
    _total,
)
from tests.agent.nous_portal_support import wire as wire  # noqa: PLC0414 -- pytest fixture import
from tests.agent.nous_portal_support import workers as workers  # noqa: PLC0414 -- pytest fixture import
from tests.waiting import wait_until
from tui_gateway import server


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
