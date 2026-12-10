"""Main Hermes's chat for the awareness tests: the Bot Chat door, as the gateway's owner runs it.

``gateway.session_cron.post_to_bot_chat`` needs the profile's gateway in this process. Here it is the
same contract on the profile's real store: the chat found by its title ``Bot Chat`` (minted hidden
when missing), the text appended as the profile's own ``assistant`` message, ``(None, chat_id)``.
``MainChat.down`` makes it refuse the way a profile whose gateway runs elsewhere does.
"""

from __future__ import annotations

import pytest


class MainChat:
    def __init__(self):
        self.down = False
        self.posts: list[tuple[str, str]] = []

    def post(self, home, text):
        from awareness.session import open_store
        from persistence.conversation.messages import NewMessage
        from persistence.conversation.sessions import NewSession
        from persistence.core.identity import SessionId

        if self.down:
            return "no gateway in this process owns the Bot Chat", ""
        store = open_store()
        try:
            row = store.sessions.get_by_title("Bot Chat")
            if row is None:
                store.sessions.create(NewSession(session_id=SessionId("bot-chat-main"), source="local"))
                store.sessions.set_title("bot-chat-main", "Bot Chat")
                store.sessions.set_hidden("bot-chat-main", True)
                row = store.sessions.get("bot-chat-main")
            chat_id = str(store.lineage.tip(row.session_id) or row.session_id)
            store.messages.append(chat_id, NewMessage.from_live({"role": "assistant", "content": text}))
        finally:
            store.close()
        self.posts.append((chat_id, text))
        return None, chat_id

    def texts(self) -> list[str]:
        return [text for _chat, text in self.posts]


@pytest.fixture(autouse=True)
def main_chat(monkeypatch) -> MainChat:
    from gateway import session_cron

    chat = MainChat()
    monkeypatch.setattr(session_cron, "post_to_bot_chat", chat.post)
    return chat
