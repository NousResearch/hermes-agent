"""The classic CLI answers a card on its question panel."""

import asyncio

import pytest

from hermes_cli import gateway_agent

PARAMS = {"rev": 3, "view": {
    "title": "Let this agent use your Gmail?",
    "actions": [{"id": "allow", "label": "Allow", "role": "primary"}, {"id": "not_now", "label": "Not now", "role": "decline"}],
    "link": {"label": "Review in Nous Portal", "url": "https://portal.test/grants/gr_1"}}}


@pytest.mark.parametrize("picked, typed, action, opened", [
    ("Review in Nous Portal", False, "allow", ["https://portal.test/grants/gr_1"]),
    ("Not now", False, "not_now", []),
    ("Review in Nous Portal", True, None, []),
    (None, False, None, []),
], ids=["opens the page", "declines", "typed words press nothing, even a button's", "closed"])
def test_the_panel_answers_with_a_button_or_with_nothing(monkeypatch, picked, typed, action, opened):
    pages, asked = [], []
    monkeypatch.setattr(gateway_agent.webbrowser, "open", pages.append)

    def panel(questions):
        asked.extend(questions)
        return {"answers": {"card": picked}, **({"typed": ["card"]} if typed else {})}

    assert gateway_agent.card_reply(panel, PARAMS) == {"rev": 3, "action": action}
    assert pages == opened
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
