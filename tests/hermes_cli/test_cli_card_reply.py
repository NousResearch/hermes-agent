"""The classic CLI answers a card on its question panel."""

import time

import pytest

from hermes_cli import gateway_agent

PARAMS = {"rev": 3, "view": {
    "title": "Let this agent use your Gmail?",
    "actions": [{"id": "allow", "label": "Allow", "role": "primary"}, {"id": "not_now", "label": "Not now", "role": "decline"}],
    "link": {"label": "Review in Nous Portal", "url": "https://portal.test/grants/gr_1"}}}


@pytest.mark.parametrize("picked, typed, action, opened, said", [
    ("Review in Nous Portal", False, "allow", ["https://portal.test/grants/gr_1"], []),
    ("Not now", False, "not_now", [], []),
    ("Review in Nous Portal", True, None, [], ["Review in Nous Portal"]),
], ids=["opens the page", "declines", "typed words press nothing, even a button's"])
def test_the_panel_answers_with_a_button_or_passes_on_what_was_typed(monkeypatch, picked, typed, action, opened, said):
    pages, asked, passed_on = [], [], []
    monkeypatch.setattr(gateway_agent, "open_browser", pages.append)

    def panel(questions, timeout):
        asked.extend(questions)
        assert 595 < timeout < 620, "the panel stays for as long as the card does"
        return {"answers": {"card": picked}, "outcome": "submitted", **({"typed": ["card"]} if typed else {})}

    assert gateway_agent.card_reply(panel, {**PARAMS, "deadline_at": time.time() + 600}, passed_on.append) == {"rev": 3, "action": action}
    assert (pages, passed_on) == (opened, said)
    assert "https://portal.test/grants/gr_1" in asked[0]["question"]
def test_a_panel_closed_by_ctrl_c_is_not_a_not_now():
    """Not now ends the request on the Portal; stopping the turn leaves its link working."""
    def panel(_questions, timeout):
        return {"answers": {}, "outcome": "cancelled"}

    with pytest.raises(RuntimeError):
        gateway_agent.card_reply(panel, {**PARAMS, "deadline_at": time.time() + 600}, lambda _text: None)
