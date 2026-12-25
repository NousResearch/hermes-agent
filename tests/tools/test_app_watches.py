"""``manage_connections`` watch, against stand-ins for the Portal's ``/api/v1/watches`` and the events service.

The Portal stand-in follows the Portal's contract: a watch needs the person's permission, asking twice is one watch,
and an agent ends only its own."""

import base64
import json
import threading

import pytest

from tools.connectors.event_inbox import EventInbox
from tools.connectors.events_plane import EventsPlaneClient, subscription_id_of
from tools.connectors.portal.client import PortalConnectorClient
from tools.connectors.targets import HostedTarget
from tools.connectors.watches import Services, start_watch, stop_watch

TOKEN = f"h.{base64.urlsafe_b64encode(json.dumps({'agent_id': 'inst_1'}).encode()).decode().rstrip('=')}.s"
ASK = {"trigger": "GITHUB_ISSUE_ADDED_EVENT", "what": "new issues in hermes", "config": {"repo": "hermes"}}


class Reply:
    headers: dict = {}

    def __init__(self, status_code, body=None):
        self.status_code, self._body = status_code, body

    def json(self):
        return self._body


class Nous:
    """Both services. *allowed*: whether the person let this agent watch the account."""

    def __init__(self, *, allowed=True, subscribes=True):
        self.allowed, self.subscribes = allowed, subscribes
        self.watches, self.subscriptions = {}, {}

    def watched_by(self, agent, *, is_you=False, profile="default"):
        self._add(ASK, agent, is_you, profile)

    def _add(self, ask, agent, is_you, profile):
        watch_id = f"watch_{agent}_{profile}"
        self.watches[watch_id] = {
            "watch_id": watch_id, "trigger_id": "trg_1", "account_id": "acct_1", "connection_id": "ca_1", "connector": "github",
            "trigger_slug": ask["trigger"], "trigger_config": ask["config"], "profile": profile, "status": "on",
            "detail": None, "delivery": "webhook", "polling_interval_minutes": None,
            "agent": {"id": agent, "name": agent, "is_you": is_you}}
        return self.watches[watch_id]

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        path = url.removeprefix("https://nous.test").partition("?")[0]
        name = path.rpartition("/")[2]
        match method, path.removesuffix(name):
            case "GET", "/api/v1/connectors/":
                return Reply(200, {"accounts": [{
                    "connectionId": "ca_1", "connector": "github", "status": "active", "label": "work", "alias": "work",
                    "active": True, "createdAt": "", "updatedAt": ""}]})
            case "GET", "/api/v1/":
                return Reply(200, {"watches": list(self.watches.values())})
            case "POST", "/api/v1/":
                if not self.allowed:
                    return Reply(403, {"error": "forbidden", "code": "ACCESS_REQUIRED"})
                asked = {"trigger": json["trigger_slug"], "config": json["trigger_config"]}
                return Reply(201, self._add(asked, "inst_1", True, json["profile"]))
            case "DELETE", "/api/v1/watches/":
                mine = self.watches.get(name, {"agent": {"is_you": False}})["agent"]["is_you"]
                return Reply(204) if mine and self.watches.pop(name) else Reply(404, {"error": "not_found"})
            case "POST", "/api/v1/grants/":
                return Reply(201, {"request_id": "gr_1", "approve_url": "https://nous.test/grants/gr_1",
                                   "expires_at": "2999-01-01T00:00:00.000Z"})
            case "GET", "/api/v1/grants/requests/gr_1/":
                return Reply(200, {"status": "approved" if self.allowed else "pending"})
            case "PUT", "/v1/events/subscriptions/":
                if not self.subscribes:
                    return Reply(400, {"error": "invalid_request", "detail": "rule: unknown op"})
                self.subscriptions[name] = json
                return Reply(201, {})
            case "DELETE", "/v1/events/subscriptions/":
                return Reply(204) if self.subscriptions.pop(name, None) else Reply(404, {"error": "not_found"})
        raise AssertionError(f"no {method} {path}")


class Person:
    """Presses *presses* in turn, one for each card shown."""

    def __init__(self, nous, *presses, before=lambda nous: None):
        self.nous, self.presses, self.before, self.cards, self.watching = nous, list(presses), before, [], []

    def draws(self, _card_type):
        return True

    def ask(self, request, on_answer):
        self.cards.append(request["view"])
        self.watching.append(len(self.nous.watches))
        self.before(self.nous)
        threading.Thread(target=on_answer, args=({"rev": request["rev"], "action": self.presses.pop(0)},)).start()
        return lambda _reason: None

    def send(self, _event, _payload):
        pass


@pytest.fixture
def ask(tmp_path):
    inbox = EventInbox(tmp_path / "event_inbox.db")

    def run(nous, person, **change):
        using = Services(
            PortalConnectorClient(transport=nous, endpoint_resolver=lambda: "https://nous.test",
                                  header_provider=lambda _url: {"Authorization": f"Bearer {TOKEN}"}),
            EventsPlaneClient(transport=nous, origin=lambda: "https://nous.test", read_token=lambda: TOKEN), lambda: inbox)
        run.using = using
        return json.loads(start_watch(HostedTarget("github"), {**ASK, **change}, session_key="agent:main:local:dm:s1",
                                      card_channel=lambda: person, using=using))

    run.inbox = inbox
    return run


def _labels(view):
    return [view["title"], *(action["label"] for action in view["actions"])]


@pytest.mark.parametrize("press, status", [("start", "watching"), ("not_now", "declined"), (None, "dismissed")],
                         ids=["Watch", "Not now", "typed yes instead"])
def test_only_a_press_starts_a_watch(ask, press, status):
    nous = Nous()
    person = Person(nous, press)
    assert ask(nous, person)["status"] == status
    assert person.watching == [0], "nothing is made before the person answers"
    assert _labels(person.cards[0]) == ["Let this agent watch your GitHub?", "Watch", "Not now"]
    started = int(status == "watching")
    assert (len(nous.watches), len(nous.subscriptions), len(ask.inbox.watches())) == (started,) * 3


@pytest.mark.parametrize("other, title, start, still_there", [
    ({"agent": "daimon"}, "Already watched by daimon", "Watch here too", True),
    ({"agent": "inst_1", "is_you": True, "profile": "inbox"}, "Already watched by your inbox profile", "Move here", False),
], ids=["an agent on another machine", "another profile of this Hermes"])
@pytest.mark.parametrize("press", ["start", "keep"])
def test_a_watch_another_agent_has_is_never_doubled_without_asking(ask, other, title, start, still_there, press):
    nous = Nous()
    nous.watched_by(**other)
    [theirs] = nous.watches
    person = Person(nous, press)
    status = ask(nous, person)["status"]
    assert _labels(person.cards[0]) == [title, start, "Keep there"]
    if press == "keep":
        assert (status, list(nous.watches), ask.inbox.watches()) == ("kept_there", [theirs], [])
    else:
        assert (status, theirs in nous.watches, len(ask.inbox.watches())) == ("watching", still_there, 1)


def test_a_watch_without_access_asks_for_it_on_the_agent_grant_card_and_then_starts(ask):
    nous = Nous(allowed=False)

    def allow_on_the_second_card(nous):
        nous.allowed = len(person.cards) == 2

    person = Person(nous, "start", "allow", before=allow_on_the_second_card)
    assert ask(nous, person)["status"] == "watching"
    assert [view["title"] for view in person.cards] == ["Let this agent watch your GitHub?", "GitHub access"]


def test_a_rule_the_events_service_refuses_leaves_no_watch_behind(ask):
    nous = Nous(subscribes=False)
    assert "rule: unknown op" in ask(nous, Person(nous, "start"), rule={"field": "x", "op": "?"})["error"]
    assert (nous.watches, ask.inbox.watches()) == ({}, [])


def test_the_agent_changes_its_rule_and_ends_its_watch_without_a_card(ask):
    nous = Nous()
    ask(nous, Person(nous, "start"))
    nobody = Person(nous)
    [watch_id] = nous.watches
    rule = {"field": "priority", "op": "eq", "value": 1}
    assert ask(nous, nobody, rule=rule)["watch_id"] == watch_id
    assert nous.subscriptions[subscription_id_of(watch_id)]["rule"] == rule
    assert json.loads(stop_watch(watch_id, using=ask.using))["status"] == "ended"
    assert (nobody.cards, nous.watches, nous.subscriptions, ask.inbox.watches()) == ([], {}, {}, [])
