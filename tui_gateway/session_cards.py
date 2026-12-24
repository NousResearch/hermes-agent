from __future__ import annotations

from tools.cards.model import CardView
from tools.cards.text import card_text
from tui_gateway import server_requests


def tell_clients_without_cards(clients, sid: str, view: dict) -> None:
    """A client that draws no cards gets the card's words and link as a line in the chat."""
    text = card_text(CardView.model_validate(view))
    if text is None:
        return
    for client in clients:
        if not server_requests.draws_cards(client):
            client.write({"jsonrpc": "2.0", "method": "event",
                          "params": {"type": "notice", "session_id": sid, "payload": {"message": text}}})


class SessionCards:
    def __init__(self, sid: str):
        self._sid = sid
        self._told: set[str] = set()

    def _clients(self) -> list:
        from tui_gateway import server
        # Bound onto server by session_transports.register, which ty cannot see.
        return server._session_live_transports(server._sessions.get(self._sid))  # ty: ignore[missing-attribute]

    def draws(self, card_type):
        """One client that draws cards is enough. The Connect card also reaches the others, as events."""
        clients = self._clients()
        return any(map(server_requests.draws_cards if card_type != "connect" else server_requests.shows_connect, clients))

    def ask(self, request, on_answer):
        connect = request["card"]["type"] == "connect"
        if not connect and request["card_id"] not in self._told:
            self._told.add(request["card_id"])
            tell_clients_without_cards(self._clients(), self._sid, request["view"])

        def answered(raw):
            # No client that draws cards can answer; one that gets the Connect card as events still may.
            if raw is None and connect and not all(map(server_requests.draws_cards, self._clients())):
                return
            on_answer(raw)
        return server_requests.send_async("card", self._sid, request, answered)

    def send(self, event, payload):
        from tui_gateway import server
        server._emit(event, self._sid, payload)
