"""The Connect card for clients that draw no cards (Hermes Tern, Desktop 1.1): events out, calls in."""

import threading

import pytest

from tests.waiting import wait_until
from tools.cards.model import InvalidAnswer
from tools.connectors import event_clients, live
from tools.connectors.contract import LINK_STILL_VALID, NOT_ALLOWED, UNKNOWN_TARGET, Actor, TargetState
from tools.connectors.operation import ConnectionOperation, Target
from tools.connectors.run import Kind, open_and_drive

TOKEN = {"name": "TOKEN", "prompt": "Token", "required": True, "secret": True, "default": ""}


class Session:
    """One chat: ``desktop`` draws the card, ``events`` are what every client hears."""

    def __init__(self):
        self.events, self.open, self.given = [], {}, []
        self.fails = set()
        self.operation = ConnectionOperation([Target("linear", "mcp", "install"), Target("notion", "mcp", "install")],
                                             session_key="s1", tool_call_id="call-1")
        self.operation.target("linear").required_env = [TOKEN]
        self.slow, self.look = self._run, lambda _operation: None
        kind = Kind(prepare=lambda _op: None, observe=lambda operation: self.look(operation),
                    run=lambda *args: self.slow(*args), note="")
        self.tool = threading.Thread(target=lambda: open_and_drive(self.operation, kind, channel=self, tick_seconds=0),
                                     daemon=True)
        self.tool.start()
        wait_until(lambda: self.open, timeout=5, what="the card")

    @property
    def clients(self):
        return event_clients.of(self.operation)

    def states(self):
        return [target.state.value for target in self.operation.targets]

    def _run(self, operation, target, env):
        self.given.append((target.name, env))
        actor = Actor.user if target.state == TargetState.failed else Actor.backend_watcher
        operation.transition(target.name, TargetState.initiated, actor)
        failed = target.name in self.fails
        operation.transition(target.name, TargetState.failed if failed else TargetState.connected, Actor.backend_watcher)

    def draws(self, _card_type):
        return True

    def send(self, event, payload):
        self.events.append((event, payload))

    def ask(self, request, on_answer):
        self.open[request["rev"]] = (request, on_answer)
        return lambda _reason: self.open.pop(request["rev"], None)

    def desktop_presses(self, action):
        request, on_answer = self.open.pop(max(self.open))
        on_answer({"rev": request["rev"], "action": action, "values": {}})


@pytest.fixture
def session():
    live._open.clear()
    session = Session()
    yield session
    session.operation.settle_if_all_resolved()
    if session.clients:
        session.clients.respond([], said=None, end=True)
    session.tool.join(5)
    assert not session.tool.is_alive() and event_clients.of(session.operation) is None


def test_the_card_goes_out_once_as_the_request_those_clients_know(session):
    session.clients.respond([("notion", None)], said=None, end=False)
    ((_event, payload),) = [entry for entry in session.events if entry[0] == "connection.request"]
    assert (payload["op_id"], payload["tool_call_id"]) == (session.operation.op_id, "call-1")
    assert [target["name"] for target in payload["targets"]] == ["linear", "notion"]
    assert payload["card_id"] == event_clients.request_payload(session.operation)["card_id"]
    assert {card["card_id"] for kind, card in session.events if kind == "card.update"} == {payload["card_id"]}
    restored = event_clients.request_payload(session.operation)
    assert [target["state"] for target in restored["targets"]] == ["pending", "skipped"]


def test_a_call_presses_the_card_and_closes_the_question_the_other_client_shows(session):
    ended = session.clients.respond([("linear", {"TOKEN": "hunter2"})], said=None, end=False)
    wait_until(lambda: session.states()[0] == "connected", timeout=5, what="the install")
    assert (ended, session.given) == (False, [("linear", {"TOKEN": "hunter2"})])
    wait_until(lambda: len(session.open) == 1, timeout=5, what="one open question")
    session.desktop_presses("skip:notion")
    session.tool.join(5)
    assert session.states() == ["connected", "skipped"]
    assert "hunter2" not in str(session.events)


def test_an_answer_with_several_rows_is_taken_row_by_row(session):
    assert session.clients.respond([("linear", {"TOKEN": "x"}), ("notion", None)], said=None, end=False) in (True, False)
    session.tool.join(5)
    assert session.states() == ["connected", "skipped"]


@pytest.mark.parametrize("answer", [[("linear", {})], [("linear", {"TOKEN": " ", "OTHER": "x"})][:0] + [("gone", None)],
                                    [("notion", None), ("linear", {})]],
                         ids=["a required value is missing", "no such row", "one bad row of two"])
def test_an_answer_the_card_does_not_offer_is_refused_whole(session, answer):
    with pytest.raises(InvalidAnswer):
        session.clients.respond(answer, said=None, end=False)
    assert session.states() == ["pending", "pending"] and session.given == []


def test_try_again_runs_a_failed_row_and_says_why_it_cannot_run_another(session):
    clients = session.clients
    session.fails.add("notion")
    clients.respond([("notion", {})], said=None, end=False)
    wait_until(lambda: session.states()[1] == "failed", timeout=5, what="the failure")
    assert (clients.run_again(["gone"]), clients.run_again(["linear"])) == (UNKNOWN_TARGET, LINK_STILL_VALID)
    session.fails.clear()
    assert clients.run_again(["notion"]) is None
    assert session.states()[1] == "connected" and [name for name, _ in session.given] == ["notion", "notion"]


def test_a_failed_row_that_needs_values_is_not_tried_again_without_them(session):
    session.fails.add("linear")
    session.clients.respond([("linear", {"TOKEN": "x"})], said=None, end=False)
    wait_until(lambda: session.states()[0] == "failed", timeout=5, what="the failure")
    assert session.clients.run_again(["linear"]) == NOT_ALLOWED


def test_a_press_that_loses_to_another_client_is_made_on_the_next_question(session):
    wait_until(lambda: len(session.open) == 1, timeout=5, what="the question")
    session.desktop_presses("skip:notion")
    session.clients.respond([("linear", None)], said=None, end=False)
    session.tool.join(5)
    assert session.states() == ["skipped", "skipped"]


def test_two_clients_that_approve_one_row_at_once_run_it_once(session):
    """The second approval arrives while the first is carried out, and the run fails: that is not a Try again."""
    taken, carry_on, send = threading.Event(), threading.Event(), session.send

    def hold(event, payload):
        send(event, payload)
        if payload.get("state") == "working" and not taken.is_set():
            taken.set()
            carry_on.wait(5)

    session.send = hold
    session.fails.add("notion")
    session.desktop_presses("run:notion")
    assert taken.wait(5)
    other = threading.Thread(target=session.clients.respond, args=([("notion", {})],), kwargs={"said": None, "end": False})
    other.start()
    wait_until(lambda: session.clients._presses, timeout=5, what="the second approval")
    carry_on.set()
    other.join(5)
    assert not other.is_alive()
    wait_until(lambda: session.states()[1] == "failed", timeout=5, what="the failure")
    assert [name for name, _ in session.given] == ["notion"]


def test_a_continue_that_a_row_change_overtook_still_ends_the_card(session):
    """The person continues while the watcher reads an account whose state then changes under the answer."""
    reading, carry_on = threading.Event(), threading.Event()

    def look(operation):
        if not reading.is_set():
            reading.set()
            carry_on.wait(5)
            operation.transition("notion", TargetState.skipped, Actor.user)

    session.look = look
    assert reading.wait(5)
    ended = []
    caller = threading.Thread(target=lambda: ended.append(session.clients.respond([], said=None, end=True)))
    caller.start()
    wait_until(lambda: not session.open, timeout=5, what="the press to leave")
    carry_on.set()
    caller.join(5)
    session.tool.join(5)
    assert (ended, session.states()) == ([True], ["not_connected", "skipped"])


def test_approve_and_continue_in_one_answer_waits_for_what_was_approved(session):
    slow, run = threading.Event(), session._run

    def run_slowly(*args):
        slow.wait(5)
        run(*args)

    session.slow = run_slowly
    threading.Timer(0.3, slow.set).start()
    assert session.clients.respond([("notion", {})], said=None, end=True)
    session.tool.join(5)
    assert session.states() == ["not_connected", "connected"]


def test_not_now_for_every_row_skips_the_rest_when_one_has_just_connected(session):
    session.operation.transition("notion", TargetState.initiated, Actor.backend_watcher)
    session.operation.transition("notion", TargetState.connected, Actor.backend_watcher)
    session.clients.respond([("notion", None), ("linear", None)], said=None, end=True)
    session.tool.join(5)
    assert session.states() == ["skipped", "connected"]


def test_a_skip_stands_when_its_row_fails_while_the_ones_before_are_carried_out(session):
    """The person declined the app; that its link died meanwhile changes nothing."""
    ask = session.ask

    def fail_notion_after_the_first(request, on_answer):
        if session.states() == ["skipped", "pending"]:
            session.operation.transition("notion", TargetState.initiated, Actor.backend_watcher)
            session.operation.transition("notion", TargetState.failed, Actor.backend_watcher)
        return ask(request, on_answer)

    session.ask = fail_notion_after_the_first
    session.clients.respond([("linear", None), ("notion", None)], said=None, end=True)
    session.tool.join(5)
    assert session.states() == ["skipped", "skipped"]


def test_try_again_waits_for_the_run_that_just_failed_to_end(session):
    """The row says failed a moment before its run is over."""
    run, over = session._run, threading.Event()

    def end_late(*args):
        run(*args)
        over.wait(5)

    session.slow = end_late
    session.fails.add("notion")
    threading.Timer(0.6, over.set).start()
    session.clients.respond([("notion", {})], said=None, end=False)
    wait_until(lambda: session.states()[1] == "failed", timeout=5, what="the failure")
    session.fails.clear()
    assert session.clients.run_again(["notion"]) is None
    assert session.states()[1] == "connected"
