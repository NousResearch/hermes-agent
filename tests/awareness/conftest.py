"""Main Hermes's chat for the awareness tests: the Bot Chat door, as the gateway's owner runs it.

``gateway.session_cron.post_to_bot_chat`` needs the profile's gateway in this process. Here it is the
same contract on the profile's real store: the chat found by its title ``Bot Chat`` (minted hidden
when missing), the text appended as the profile's own ``assistant`` message, ``(None, chat_id)``; a
``request_id`` admitted before on the same chat is replayed, never appended twice (``admit_route_wake``'s
dedupe is per route); a post bound to a chat (``target``) is retried there while it exists.
``MainChat.down`` makes it refuse the way a profile whose gateway runs elsewhere does.
"""

from __future__ import annotations

import threading

import pytest


class MainChat:
    def __init__(self):
        self.down = False
        self.posts: list[tuple[str, str]] = []
        self.admitted: dict[str, str] = {}  # request_id -> chat it was last admitted on
        self.identities: set[tuple[str, str]] = set()  # (logical chat, request_id): the replay dedupe
        self.chats: set[str] = set()  # every Bot Chat a post resolved by its title
        self.lose_reply = False  # admit, then report a timeout (the owner never confirmed)

    def post(self, home, text, request_id=None, before_post=None, *, target=None, pin=None, unpin=None,
             release=None):
        from awareness.session import carries_awareness_data, open_store
        from persistence.conversation.messages import NewMessage
        from persistence.conversation.sessions import NewSession
        from persistence.core.identity import SessionId

        if self.down:
            return "no gateway in this process owns the Bot Chat", ""
        store = open_store()
        try:
            # The chat a previous attempt was bound to takes the retry while it exists, whatever its
            # title now; else the chat titled ``Bot Chat`` (``gateway.session_cron.post_to_bot_chat``).
            row = store.sessions.get(target) if target else None
            sticky = row is not None
            if not sticky:
                row = store.sessions.get_by_title("Bot Chat")
                if row is None:
                    fresh = f"bot-chat-{len(self.chats) or 'main'}"
                    store.sessions.create(NewSession(session_id=SessionId(fresh), source="local"))
                    store.sessions.set_title(fresh, "Bot Chat")
                    store.sessions.set_hidden(fresh, True)
                    row = store.sessions.get(fresh)
                self.chats.add(row.session_id)
            chat_id = str(store.lineage.tip(row.session_id) or row.session_id)
            if before_post is not None:
                before_post(chat_id)
            if pin is not None and not pin(row.session_id):
                return "the post is bound to another chat by a concurrent attempt", chat_id
            # The admission identity is the chat's route plus the id: only the same chat replays it.
            identity = (row.session_id, request_id)
            if request_id is not None and identity in self.identities:
                return None, chat_id  # an exact replay: the row already admitted
            self.marked_when_admitted = carries_awareness_data(store, chat_id)
            store.messages.append(chat_id, NewMessage.from_live({"role": "assistant", "content": text}))
        finally:
            store.close()
        self.posts.append((chat_id, text))
        if request_id is not None:
            self.admitted[request_id] = chat_id
            self.identities.add(identity)
        if self.lose_reply:
            self.lose_reply = False
            return f"local chat {chat_id}: delivery not confirmed: TimeoutError()", ""
        return None, chat_id

    def texts(self) -> list[str]:
        return [text for _chat, text in self.posts]


@pytest.fixture(autouse=True)
def main_chat(monkeypatch) -> MainChat:
    from gateway import session_cron

    chat = MainChat()
    monkeypatch.setattr(session_cron, "post_to_bot_chat", chat.post)
    return chat


@pytest.fixture(autouse=True)
def portal_rows(monkeypatch) -> list[dict]:
    """The Portal's account listing (``awareness.accounts._portal_accounts``), empty until a test (or
    :func:`watch`) adds rows: every awareness read resolves the watched account against it."""
    from awareness import accounts

    rows: list[dict] = []
    monkeypatch.setattr(accounts, "_portal_accounts", lambda app, retired=False: [
        r for r in rows if r["connector"] == app and (retired or not r.get("disabled"))])
    return rows


@pytest.fixture
def session_contended(monkeypatch):
    """``session_contended(thread_name, event)``: ``event`` is set the moment the thread named
    ``thread_name`` finds the awareness session's lock (``awareness.session.session_owner``) held by
    another owner, at the kernel lock attempt itself. A test holding the session waits on it instead of
    a fixed time, so a second job that never waits for the session is caught every run."""
    from hermes_cli import auth

    watched: dict[str, threading.Event] = {}
    kernel_lock = auth._kernel_lock

    def contended_lock(lock_file, acquire):
        try:
            kernel_lock(lock_file, acquire)
        except (BlockingIOError, OSError) as exc:
            event = watched.get(threading.current_thread().name)
            if (event is not None and acquire and auth._is_lock_contention(exc)
                    and str(getattr(lock_file, "name", "")).endswith("awareness-session.lock")):
                event.set()
            raise

    monkeypatch.setattr(auth, "_kernel_lock", contended_lock)

    def watch(thread_name: str, event: threading.Event) -> threading.Event:
        watched[thread_name] = event
        return event

    return watch


@pytest.fixture
def watch(portal_rows):
    """Watch ``entry`` the way ``hermes connectors watch`` leaves it: consent and its watcher job (a
    read needs a running watcher), and for a hosted entry with an id, that connection listed active."""
    from awareness.consent import WatchAccount, set_watching
    from awareness.watch_jobs import ensure_watcher_job

    def watch(entry: str):
        account = WatchAccount.parse(entry)
        set_watching(account, True)
        ensure_watcher_job(account)
        if account.app and account.connection_id and not any(
                r["connectionId"] == account.connection_id for r in portal_rows):
            portal_rows.append({"connector": account.app, "connectionId": account.connection_id,
                                **({"alias": account.account} if account.account else {})})
        return account

    return watch
