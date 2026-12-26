"""A card type defined in one place goes through its whole life on a channel that knows nothing about it."""

import threading

import pytest

from tools.cards.model import CardAction, CardDefinition, CardField, CardModel, CardState, CardView
from tools.cards.run import Card, run_card


class Lunch(CardModel):
    place: str
    booked: bool = False


LUNCH = CardDefinition("lunch", Lunch, lambda data: CardView(
    title=f"Book {data.place}?",
    fields=[CardField(id="seats", label="Seats", kind="select", required=True, options=["2", "4"])],
    actions=[CardAction(id="book", label="Book", role="primary"),
             CardAction(id="no", label="Not now", role="decline")]))


class Person:
    """Answers each question with the next entry of *answers*; ``rev`` defaults to the one shown."""

    def __init__(self, *answers):
        self.answers, self.shown, self.updates, self.withdrawn = list(answers), [], [], []

    def ask(self, request, on_answer):
        self.shown.append(request)
        if self.answers:
            answer = self.answers.pop(0)
            threading.Thread(target=on_answer, args=(answer and {"rev": request["rev"], **answer},)).start()
        return self.withdrawn.append

    def draws(self, _card_type):
        return True

    def send(self, event, payload):
        assert event == "card.update"
        self.updates.append(payload)


def _run(person, *, on_answer=lambda card, answer: card.change(state=CardState.done), timeout=5, **options):
    card = Card(LUNCH, Lunch(place="Blue Tokai"), timeout_seconds=timeout, tool_call_id="call-1")
    return run_card(card, person, on_answer=on_answer, tick_seconds=0, **options)


@pytest.mark.parametrize("answer, state", [
    ({"action": "book", "values": {"seats": "2"}}, "done"),
    ({"action": "no"}, "declined"),
    ({"action": None}, "dismissed"),
    (None, "withdrawn"),
], ids=["accepted", "declined", "sent a message instead", "nobody left to answer"])
def test_the_first_valid_answer_settles_the_card(answer, state):
    person = Person(answer)
    assert _run(person).state == state
    assert [shown["view"]["title"] for shown in person.shown] == ["Book Blue Tokai?"]
    assert person.updates[-1]["state"] == state


def test_a_no_still_being_handed_over_when_the_time_runs_out_counts(monkeypatch):
    """The channel took it and is telling its other clients first."""
    monkeypatch.setattr("tools.cards.run._WAIT_SLICE_SECONDS", 0.01)
    asked = []

    class Slow(Person):
        def ask(self, request, on_answer):
            asked.append(request)

            def withdraw(_reason):
                threading.Timer(0.03, on_answer, [{"rev": request["rev"], "action": "no"}]).start()
                return False
            return withdraw

    assert (_run(Slow(), timeout=0.02).state, len(asked)) == ("declined", 1)


@pytest.mark.parametrize("bad", [
    {"action": "book", "values": {"seats": "2"}, "rev": 0},
    {"action": "book", "values": {"seats": "9"}},
    {"action": "book"},
    {"action": "approve_everything"},
    {"action": "no", "values": {"admin": True}},
], ids=["an older revision", "not an option", "a required field empty", "an unknown action", "an unknown field"])
def test_an_answer_that_does_not_fit_what_was_shown_changes_nothing_and_the_card_is_asked_again(bad):
    taken = []
    person = Person(bad, {"action": "no"})
    card = _run(person, on_answer=lambda _card, answer: taken.append(answer))
    assert (card.state, taken, len(person.shown)) == ("declined", [], 2)


def test_a_card_left_open_by_its_handler_is_asked_again_as_it_stands_now():
    def on_answer(card, _answer):
        booked = card.data.booked
        card.change(data=card.data.model_copy(update={"booked": True, "place": "Third Wave"}),
                    state=CardState.done if booked else CardState.open)

    book = {"action": "book", "values": {"seats": "4"}}
    person = Person(book, book)
    assert _run(person, on_answer=on_answer).state == "done"
    assert [shown["card"]["data"]["place"] for shown in person.shown] == ["Blue Tokai", "Third Wave"]
    revisions = [frame["rev"] for frame in person.updates]
    assert revisions == sorted(set(revisions))


def test_a_change_seen_while_waiting_settles_the_card_and_closes_the_question():
    person = Person()
    card = _run(person, observe=lambda card: card.change(state=CardState.done, outcome="Booked on the phone"))
    assert (card.state, person.withdrawn) == ("done", ["resolved"])
    assert person.updates[-1]["outcome"] == "Booked on the phone"


def test_a_card_that_changes_under_the_person_is_asked_again():
    """The place changed while they were reading, so an answer to the old card must not count for the new one."""
    person = Person()
    moved = []

    def observe(card):
        if not moved:
            moved.append(card)
            person.answers.append({"action": "no"})
            card.change(data=card.data.model_copy(update={"place": "Third Wave"}))

    assert _run(person, observe=observe).state == "declined"
    assert [shown["card"]["data"]["place"] for shown in person.shown] == ["Blue Tokai", "Third Wave"]
    assert set(person.withdrawn) == {"resolved"}


def test_a_connect_press_carries_the_fields_of_its_own_row_only():
    from tools.cards.connect import CONNECT, ConnectData
    from tools.cards.model import CardAnswer, InvalidAnswer, check_answer

    token = {"name": "TOKEN", "prompt": "Token", "required": True, "secret": True, "default": "saved-secret"}
    row = lambda name: {"name": name, "kind": "mcp", "action": "install", "state": "pending", "required_env": [token]}
    view = CONNECT.view(ConnectData.model_validate({"op_id": "op-1", "targets": [row("linear"), row("notion")]}))
    check_answer(view, 1, CardAnswer(rev=1, action="run:linear", values={"TOKEN:linear": "x"}))
    for action, values in (("run:linear", {"TOKEN:linear": "x", "TOKEN:notion": "y"}), ("run:notion", {"TOKEN:linear": "x"}),
                           ("skip:linear", {"TOKEN:linear": "x"})):
        with pytest.raises(InvalidAnswer):
            check_answer(view, 1, CardAnswer(rev=1, action=action, values=values))
