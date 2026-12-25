"""``manage_connections`` action ``display``: the desktop directory card.

Contracts:
- on desktop the call emits a card with no targets, waits for Continue or the deadline, and reports what is
  connected, computed from the gateway list read at the start and at settle; the deadline adds timed_out,
  and words typed in the composer settle it like Continue and come back as said
- without a card surface it returns at once with the status list and where to connect
"""

import json
from unittest.mock import patch

import pytest

from tests.connect_card import CONTINUE, Person, say
from tools.connectors import live
from tools.connectors.tool import manage_connections


@pytest.fixture(autouse=True)
def _clean_live():
    live._open.clear()
    yield
    live._open.clear()


class ListFake:
    def __init__(self, connected):
        self.connected = set(connected)

    def list_connectors(self, *, timeout=None):
        return [{"connector": s, "connected": s in self.connected} for s in ("gmail", "linear", "slack")]


def _display(gw, *, person, card_surface):
    return json.loads(manage_connections(
        {"action": "display", "connectors": ["slack", "linear"]}, client_factory=lambda: gw,
        card_channel=person, card_surface=card_surface, session_id="s1",
    ))


@pytest.mark.parametrize("ending, extra", [
    ([CONTINUE], {}), ([], {"timed_out": True}), ([say(" maybe later ")], {"said": "maybe later"}),
], ids=["continue", "deadline", "said"])
def test_display_waits_for_the_user_and_reports_what_they_connected(ending, extra):
    gw = ListFake({"gmail"})
    # The user connects Slack while the card is open, then presses Continue, walks away or types an answer.
    person = Person(*ending, on_shown=lambda _data: gw.connected.add("slack"))

    with patch("tools.connectors.operation.OPERATION_DEADLINE_SECONDS", 60 if ending else 1):
        out = _display(gw, person=person, card_surface=True)

    assert len(person.shown) == 1
    assert person.first["targets"] == [] and person.first["display"] == {"suggested": ["slack", "linear"]}
    assert out == {"connected": ["gmail", "slack"], "newly_connected": ["slack"], "suggested": ["slack", "linear"], **extra}
    assert not live._open


def test_display_without_a_card_returns_the_status_list_at_once():
    out = _display(ListFake({"gmail"}), person=Person(), card_surface=False)

    assert {row["connector"]: row["connected"] for row in out["connectors"]}["gmail"] is True
    assert "desktop app" in out["note"]
    assert not live._open
