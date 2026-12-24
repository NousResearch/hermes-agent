"""``manage_connections`` action ``request_access`` against a Portal that keeps the human half to itself.

The stand-in follows GRANT-REQUEST-CONTRACT: the agent's login may create a request and read its status; anything
else it asks for is refused, and the account names live only behind the refused route."""

import json
import threading

import pytest

from tools.connectors import effects
from tools.connectors.gateway import config as gateway_config
from tools.connectors.grants import permissions_from, request_access
from tools.connectors.portal.client import PortalConnectorClient
from tools.connectors.tool import manage_connections
from tools.managed_gateway_identity import connector_headers

ACCOUNT = "sid.private@example.com"


class Reply:
    headers: dict = {}

    def __init__(self, status_code, body):
        self.status_code, self._body = status_code, body

    def json(self):
        return self._body


class Portal:
    def __init__(self, *, exists=True, broken=False, quiet=False):
        self.exists, self.broken, self.quiet = exists, broken, quiet
        self.status, self.created, self.calls = "pending", None, []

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
        if self.quiet:
            return Reply(429, {"error": "ask_again_later"})
        if (method, path) == ("POST", "/api/v1/grants/requests"):
            self.created = json
            return Reply(200, {"request_id": "gr_1", "approve_url": "https://portal.test/grants/gr_1",
                               "expires_at": "2026-12-24T18:00:00.000Z"})
        if (method, path) == ("GET", "/api/v1/grants/requests/gr_1/status"):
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

    def publish(self, update):
        self.updates.append(update)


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
    monkeypatch.setattr("tools.cards.run.is_interrupted", lambda: True)
    assert _ask(Portal(), _answer(None))[0]["status"] == "withdrawn"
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


@pytest.mark.parametrize("permissions, asked", [
    (None, ["read"]), (["write"], ["write"]), (["watch"], ["read", "watch"]), (["delete", "read"], ["read", "delete"])])
def test_the_user_is_asked_for_what_the_agent_asked_and_no_more(permissions, asked):
    assert permissions_from(permissions) == (asked, None)


def test_an_app_turned_off_for_this_agent_is_not_asked_for(monkeypatch):
    monkeypatch.setattr(gateway_config, "connector_allowed", lambda _name: False)
    result = json.loads(manage_connections({"action": "request_access", "connectors": ["gmail"]}))
    assert "turned off for this agent" in result["error"]


def test_without_a_card_the_agent_gets_the_link_to_show():
    result = json.loads(request_access("gmail", ["read"], None, channel=None, client=Portal().client()))
    assert (result["status"], result["approve_url"]) == ("pending", "https://portal.test/grants/gr_1")


def test_a_portal_without_grants_is_reported_in_words():
    result = json.loads(request_access("gmail", ["read"], None, channel=None, client=Portal(exists=False).client()))
    assert "cannot take access requests yet" in result["error"]


@pytest.mark.parametrize("args, problem", [
    ({"connectors": ["gmail", "slack"]}, "one connector slug"),
    ({"connectors": [{"name": "gmail", "alias": "work"}]}, "one connector slug"),
    ({"connectors": ["gmail"], "permissions": ["admin"]}, "'permissions' takes any of"),
])
def test_a_request_the_user_could_not_answer_is_refused_before_it_is_sent(args, problem):
    assert problem in json.loads(manage_connections({"action": "request_access", **args}))["error"]


def test_asking_again_right_after_not_now_tells_the_agent_to_stop():
    result = json.loads(request_access("gmail", ["read"], None, channel=None, client=Portal(quiet=True).client()))
    assert "Do not ask again" in result["error"]


@pytest.mark.parametrize("pinned, sent", [("inbox-triage", "inbox-triage"), ("", "default"), ("Not a profile!", "default")])
def test_the_request_and_the_calls_it_is_for_name_the_same_profile(monkeypatch, pinned, sent):
    """Access is given to one profile; asking as another would leave the refused call refused."""
    monkeypatch.setenv("HERMES_PROFILE_NAME", pinned)
    portal = Portal()
    request_access("gmail", ["read"], None, channel=None, client=portal.client())
    assert (portal.created["profile"], portal.headers["x-hermes-profile"], connector_headers()["x-hermes-profile"]) == (sent,) * 3
