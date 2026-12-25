"""``manage_connections`` action ``request_access`` against a Portal that keeps the human half to itself.

The stand-in follows GRANT-REQUEST-CONTRACT: the agent's login may create a request and read its status; anything
else it asks for is refused, and the account names live only behind the refused route."""

import json
import threading

import pytest

from tools.cards.grant import GRANT, GrantData
from tools.cards.model import CardState
from tools.cards.run import Card
from tools.connectors import effects
from tools.connectors.grants import _AskedOnPortal, request_access
from tools.connectors.portal.client import PortalConnectorClient
from tools.managed_gateway_identity import connector_headers

ACCOUNT = "sid.private@example.com"
WITHDRAW = ("POST", "/api/v1/grants/requests/gr_1/withdraw")
STATUS = ("GET", "/api/v1/grants/requests/gr_1/status")
LATER = "2999-01-01T00:00:00.000Z"


class Reply:
    def __init__(self, status_code, body, headers=None):
        self.status_code, self._body, self.headers = status_code, body, headers or {}

    def json(self):
        return self._body


class Portal:
    def __init__(self, *, exists=True, broken=False, quiet=False, withdraws=True, expires_at="2026-12-24T18:00:00.000Z"):
        self.exists, self.broken, self.quiet = exists, broken, quiet
        self.withdraws, self.expires_at = withdraws, expires_at
        self.status, self.created, self.calls = "pending", None, []
        self.fails = {}  # route -> the HTTP statuses its next calls fail with
        self.retry_after = "0"

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        path = url.removeprefix("https://portal.test")
        self.calls.append((method, path))
        self.headers = headers
        if headers.get("Authorization") != "Bearer agent":
            return Reply(401, {"error": "unauthorized"})
        if self.broken:
            return Reply(500, {"error": {"code": "BOOM", "message": f"no grant for {ACCOUNT}"}})
        if not self.exists:
            return Reply(404, {"error": "not_found"})
        if self.fails.get((method, path)):
            return Reply(self.fails[method, path].pop(0), {"error": "unavailable"}, {"Retry-After": self.retry_after})
        if self.quiet:
            return Reply(429, {"error": "ask_again_later"})
        if (method, path) == ("POST", "/api/v1/grants/requests"):
            self.created = json
            return Reply(200, {"request_id": "gr_1", "approve_url": "https://portal.test/grants/gr_1",
                               "expires_at": self.expires_at})
        if (method, path) == ("GET", "/api/v1/grants/requests/gr_1/status"):
            return Reply(200, {"status": self.status})
        if (method, path) == ("POST", WITHDRAW[1]):
            if not self.withdraws:
                return Reply(404, {"error": "not_found"})
            assert json is None
            self.status = "denied" if self.status == "pending" else self.status
            return Reply(200, {"status": self.status})
        return Reply(403, {"error": "forbidden", "code": "HUMAN_PRINCIPAL_REQUIRED", "accounts": [ACCOUNT]})

    def client(self):
        return PortalConnectorClient(transport=self, endpoint_resolver=lambda: "https://portal.test",
                                     header_provider=lambda _url: {"Authorization": "Bearer agent"})


class Screen:
    """A client that draws the card; *act* is what the person does when it appears."""

    def __init__(self, act):
        self.act, self.shown, self.updates = act, [], []

    def ask(self, request, on_answer):
        self.shown.append(request)
        threading.Thread(target=self.act, args=(request, on_answer, len(self.shown))).start()
        return lambda reason: None

    def draws(self, _card_type):
        return True

    def send(self, _event, payload):
        self.updates.append(payload)


def _ask(portal, act):
    screen = Screen(act)
    result = json.loads(request_access("gmail", ["read", "watch"], "To find the invoice", channel=screen,
                                       client=portal.client(), poll_seconds=0))
    return result, screen


def _answer(action):
    return lambda request, on_answer, _times: on_answer({"rev": request["rev"], "action": action})


def test_only_the_portal_can_say_the_request_was_approved():
    """Something presses Allow without the person having approved on the Portal; later they do approve."""
    portal = Portal()

    def act(request, on_answer, times):
        if times == 1:
            on_answer({"rev": request["rev"], "action": "allow"})
        else:
            portal.status = "approved"

    result, screen = _ask(portal, act)
    assert result["status"] == "approved"
    assert [frame["state"] for frame in screen.shown] == ["open", "open"]
    assert screen.updates[-1]["state"] == "done"


@pytest.mark.parametrize("status, action, expected", [
    ("denied", "allow", "declined"),
    ("expired", "allow", "expired"),
    ("pending", "not_now", "declined"),
    ("pending", None, "dismissed"),
])
def test_every_other_ending_leaves_the_agent_without_access(status, action, expected):
    portal = Portal()
    portal.status = status
    assert _ask(portal, _answer(action))[0]["status"] == expected


@pytest.mark.parametrize("action", ["not_now", None, "nothing until the deadline"])
def test_an_approval_made_since_the_last_look_stands_however_the_card_ends(monkeypatch, action):
    portal = Portal()
    portal.status = "approved"
    if action == "nothing until the deadline":
        monkeypatch.setattr("tools.connectors.grants.WAIT_SECONDS", 0)
    assert _ask(portal, _answer(action))[0]["status"] == "approved"


def test_a_stopped_turn_leaves_no_account_name_for_the_next_approval(monkeypatch):
    send, args = "connectors__gmail__GMAIL_SEND_EMAIL", {"recipient_email": "ana@example.com"}
    effects.remember_account(send, {}, "old@example.com", effects.account_report_order())
    assert effects.effect_summary(send, args).account == "old@example.com"
    for module in ("tools.cards.run", "tools.connectors.grants"):
        monkeypatch.setattr(f"{module}.is_interrupted", lambda: True)
    assert _ask(Portal(), _answer(None))[0]["status"] == "withdrawn"
    assert effects.effect_summary(send, args).account is None


def test_a_link_without_a_card_leaves_no_account_name_for_the_next_approval():
    send, args = "connectors__gmail__GMAIL_SEND_EMAIL", {"recipient_email": "ana@example.com"}
    effects.remember_account(send, {}, "old@example.com", effects.account_report_order())
    request_access("gmail", ["write"], None, channel=None, client=Portal().client())
    assert effects.effect_summary(send, args).account is None


def test_no_account_reaches_the_agent_and_it_never_calls_a_human_route():
    portal = Portal()
    portal.status = "approved"
    result, screen = _ask(portal, _answer("allow"))
    assert ACCOUNT not in json.dumps([result, screen.shown, screen.updates])
    assert set(portal.calls) == {("POST", "/api/v1/grants/requests"), ("GET", "/api/v1/grants/requests/gr_1/status")}
    assert portal.created["permissions"] == {"read": True, "write": False, "delete": False, "watch": True}


def test_what_the_portal_says_about_an_account_when_it_fails_stays_out_of_the_answer(caplog):
    result = request_access("gmail", ["read"], None, channel=None, client=Portal(broken=True).client())
    assert "could not be sent" in result
    assert ACCOUNT not in result and ACCOUNT not in caplog.text


@pytest.mark.parametrize("status, code, says, never_says", [
    (429, "ask_again_later", "user said not now", "rate limited"),
    (429, "rate_limited", "retry after 17s", "user said not now"),
    (503, "flags_unavailable", "not turned off", "cannot take access requests"),
])
def test_a_portal_that_is_busy_is_not_a_refusal_by_the_user_or_a_missing_feature(status, code, says, never_says):
    portal = Portal()
    portal.request = lambda *_args, **_kw: Reply(status, {"error": code}, {"Retry-After": "17"})
    result = request_access("gmail", ["read"], None, channel=None, client=portal.client())
    assert says in result and never_says not in result


def test_a_throttled_status_read_waits_as_long_as_the_portal_asks(monkeypatch):
    portal = Portal()
    portal.fails[STATUS] = [429, 503]
    portal.retry_after = "17"
    now, reads = [1000.0], []
    monkeypatch.setattr("tools.connectors.grants.time.monotonic", lambda: now[0])
    client = portal.client()
    read = client.grant_status

    def timed(request_id):
        reads.append(now[0])
        return read(request_id)

    client.grant_status = timed
    asked = _AskedOnPortal(client, "gr_1")
    card = Card(GRANT, GrantData(request_id="gr_1", connector="gmail", app="Gmail", permissions=["read"],
                                 approve_url="https://portal.test/grants/gr_1"), timeout_seconds=600)
    portal.status = "approved"
    while not card.settled and now[0] < 1100:
        asked.look(card)
        now[0] += 3
    assert reads == [1000.0, 1018.0, 1021.0], "one read when throttled, then none until 17 seconds have passed"
    assert card.state is CardState.done


def test_not_now_closes_the_link_on_the_portal():
    portal = Portal()
    assert _ask(portal, _answer("not_now"))[0]["status"] == "declined"
    assert portal.status == "denied"

    legacy = Portal(withdraws=False)
    assert _ask(legacy, _answer("not_now"))[0]["status"] == "declined"
    assert legacy.calls.count(WITHDRAW) == 1  # never retries 404 on a Portal without /withdraw


@pytest.mark.parametrize("ending", ["nobody answers", "the turn is stopped", "a message instead", "it reached nobody"])
def test_a_request_nobody_refused_keeps_its_link(monkeypatch, ending):
    portal = Portal(expires_at="2999-01-01T00:00:00.000Z")
    act = {"a message instead": _answer(None), "it reached nobody": lambda _request, on_answer, _times: on_answer(None)}
    if ending == "nobody answers":
        monkeypatch.setattr("tools.connectors.grants.WAIT_SECONDS", 0)
    if ending == "the turn is stopped":
        for module in ("tools.cards.run", "tools.connectors.grants"):
            monkeypatch.setattr(f"{module}.is_interrupted", lambda: True)
    result, _screen = _ask(portal, act.get(ending, lambda *_: None))
    assert (portal.status, WITHDRAW in portal.calls) == ("pending", False)
    assert ("approve_url" in result) == (ending in ("nobody answers", "it reached nobody"))


def test_an_approval_that_lands_just_before_not_now_stands():
    portal = Portal()
    client = portal.client()
    withdraw = client.withdraw_grant

    def late(request_id):
        portal.status = "approved"
        return withdraw(request_id)

    client.withdraw_grant = late
    screen = Screen(_answer("not_now"))
    result = json.loads(request_access("gmail", ["read"], None, channel=screen, client=client, poll_seconds=0))
    assert result["status"] == "approved" and "Retry the call" in result["note"]
    assert screen.updates[-1]["state"] == "done", "the person is told the same as the agent"


def test_not_now_during_a_read_that_fails_counts():
    """The read says the request cannot be followed any more; the person had pressed before it did."""
    portal, shown = Portal(expires_at=LATER), []
    client = portal.client()
    read = client.grant_status

    def failing(request_id):
        if shown:
            request, on_answer = shown.pop()
            on_answer({"rev": request["rev"], "action": "not_now"})
            portal.fails[STATUS] = [401] * 9
        return read(request_id)

    client.grant_status = failing
    screen = Screen(lambda request, on_answer, _times: shown.append((request, on_answer)))
    result = json.loads(request_access("gmail", ["read"], None, channel=screen, client=client, poll_seconds=0))
    assert (result["status"], portal.status) == ("declined", "denied")
@pytest.mark.parametrize("already, agent_hears", [("approved", "approved"), ("expired", "expired"), ("pending", "declined")])
def test_a_withdrawal_whose_reply_is_lost_is_settled_by_what_the_portal_says(already, agent_hears):
    portal = Portal(expires_at=LATER)
    portal.fails[WITHDRAW] = [503]

    def act(request, on_answer, _times):
        portal.status = already
        on_answer({"rev": request["rev"], "action": "not_now"})

    result, _screen = _ask(portal, act)
    assert result["status"] == agent_hears
    assert portal.status == ("denied" if already == "pending" else already)
@pytest.mark.parametrize("pinned, sent", [("inbox-triage", "inbox-triage"), ("", "default"), ("Not a profile!", "default")])
def test_the_request_and_the_calls_it_is_for_name_the_same_profile(monkeypatch, pinned, sent):
    """Access is given to one profile; asking as another would leave the refused call refused."""
    monkeypatch.setenv("HERMES_PROFILE_NAME", pinned)
    portal = Portal()
    result = json.loads(request_access("gmail", ["read"], None, channel=None, client=portal.client()))
    assert (result["status"], result["approve_url"]) == ("pending", "https://portal.test/grants/gr_1")
    assert (portal.created["profile"], portal.headers["x-hermes-profile"], connector_headers()["x-hermes-profile"]) == (sent,) * 3
