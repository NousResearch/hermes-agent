"""Chat cards for the clients of one sidecar session."""

from __future__ import annotations

from tui_gateway import server_requests


class SessionCards:
    """``tools.cards.run.CardChannel`` over the sidecar's server requests."""

    def __init__(self, sid: str):
        self._sid = sid

    def ask(self, request, on_answer):
        return server_requests.send_async("card", self._sid, request, on_answer)

    def publish(self, update):
        from tui_gateway import server
        server._emit("card.update", self._sid, update)


def session_card_channel(sid: str) -> SessionCards | None:
    """The channel when every client of this session draws cards, else None."""
    from tui_gateway import server
    # Bound onto server by session_transports.register, which ty cannot see.
    clients = server._session_live_transports(server._sessions.get(sid))  # ty: ignore[missing-attribute]
    return SessionCards(sid) if clients and all(map(server_requests.draws_cards, clients)) else None
