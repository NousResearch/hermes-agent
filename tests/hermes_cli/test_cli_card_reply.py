"""The classic CLI answers a card on its question panel."""

import asyncio
import time

import pytest

from hermes_cli import gateway_agent

PARAMS = {"rev": 3, "deadline_at": time.time() + 600, "view": {
    "title": "Let this agent use your Gmail?",
    "actions": [{"id": "allow", "label": "Allow", "role": "primary"}, {"id": "not_now", "label": "Not now", "role": "decline"}],
    "link": {"label": "Review in Nous Portal", "url": "https://portal.test/grants/gr_1"}}}


@pytest.mark.parametrize("picked, typed, action, opened, said", [
    ("Review in Nous Portal", False, "allow", ["https://portal.test/grants/gr_1"], []),
    ("Not now", False, "not_now", [], []),
    ("Review in Nous Portal", True, None, [], ["Review in Nous Portal"]),
    (None, False, "not_now", [], []),
], ids=["opens the page", "declines", "typed words press nothing, even a button's", "closed"])
def test_the_panel_answers_with_a_button_or_passes_on_what_was_typed(monkeypatch, picked, typed, action, opened, said):
    pages, asked, passed_on = [], [], []
    monkeypatch.setattr(gateway_agent.webbrowser, "open", pages.append)

    def panel(questions, timeout):
        asked.extend(questions)
        assert 595 < timeout < 620, "the panel stays for as long as the card does"
        return {"answers": {"card": picked}, "outcome": "submitted", **({"typed": ["card"]} if typed else {})}

    assert gateway_agent.card_reply(panel, PARAMS, passed_on.append) == {"rev": 3, "action": action}
    assert (pages, passed_on) == (opened, said)
    assert "https://portal.test/grants/gr_1" in asked[0]["question"]


def test_the_cli_says_it_draws_cards_once_the_gateway_offers_them():
    """The ready frame is the first thing the socket carries, read after the connection is entered."""
    from hermes_cli.gateway_connection import GatewayConnection

    class Client:
        cards_supported = False

        def __init__(self):
            self.calls, self.events = [], asyncio.Queue()

        async def rpc(self, method, **params):
            self.calls.append((method, params))
            return {}

    async def connect_and_read(offers):
        client = Client()
        pump = asyncio.create_task(GatewayConnection()._pump(client))
        await asyncio.sleep(0)
        client.cards_supported = offers
        await client.events.put({"method": "event", "params": {"type": "gateway.ready", "payload": {}}})
        for _ in range(5):
            await asyncio.sleep(0)
        pump.cancel()
        return client.calls

    assert asyncio.run(connect_and_read(True)) == [("client.capabilities", {"cards": True})]
    assert asyncio.run(connect_and_read(False)) == []
