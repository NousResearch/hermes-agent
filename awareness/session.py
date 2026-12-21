"""Main Hermes's awareness: its working thread, and its one ongoing chat with the user.

Only the default profile, the user's main Hermes, watches accounts (awareness.consent). Every wake
runs in its working thread (root id ``awareness``, titled ``Awareness``, hidden from every chat list;
compression moves it onto a continuation, so the live tip is read each time). Its own history is its
memory of what it already told the user and what they declined.

What it says lands in the profile's ONE ongoing chat: the canonical Bot Chat Bot Mode opens (the
session titled ``Bot Chat``, found by that name, created on first need through the Bot Chat door,
born hidden), as its own message, never a turn. Each such message is indexed for the Inbox
(cron.inbox_messages) and marks the chat as carrying awareness data, which is what gives the user's
reply there the reads of the watched accounts and asks before anything goes out (awareness.outward).
A profile with no Inbox client (Desktop or the Web app) but a home channel gets it there instead.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional

__all__ = ["AWARENESS_DATA_KEY", "AWARENESS_SESSION_ID", "AWARENESS_TITLE", "Target", "append_note", "aux_cost",
           "carries_awareness_data", "chat_store", "ensure_session", "open_store", "post_to_main_chat", "resolve_target",
           "session_owner", "session_tip"]

logger = logging.getLogger(__name__)

# Longer than one read-only turn (``max_iterations=8``): a second job waits for the first, never fails.
_OWNER_WAIT_SECONDS = 1800.0
_OWNER_ATTEMPT_SECONDS = 1.0  # one lock attempt; a stop is noticed between attempts
_OWNER_HOLDER = threading.local()


@contextmanager
def session_owner() -> Iterator[None]:
    """The one writer of the awareness session, across every process of the profile (the Awareness
    tick, the check-in and the digest are separate cron jobs; managed cron runs them in separate
    processes). Held across a turn's staging, history and turn, a wake's reply with the choices line
    under it, and every note (notices, the digest), so nothing lands between a staged input and the
    turn reading it "just above", nor between a reply and its choices. Re-entrant in one thread (a
    wake runs inside the tick's hold), so nesting never deadlocks."""
    from cron.builtin_jobs import check_run
    from hermes_cli.auth import _file_lock  # health: allow PLC0415 -- the auth module is heavy; only awareness writes need it
    from hermes_constants import get_hermes_home

    # Waited for in short attempts (each releases its file on timeout), with a stop check before each:
    # a job stopped while another one holds the session gives up at once, holding and writing nothing.
    deadline = time.monotonic() + _OWNER_WAIT_SECONDS
    with ExitStack() as stack:
        while True:
            check_run()
            try:
                stack.enter_context(_file_lock(get_hermes_home() / "awareness-session.lock", _OWNER_HOLDER,
                                               _OWNER_ATTEMPT_SECONDS, "Timed out waiting for another awareness run"))
                break
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise
        yield

AWARENESS_SESSION_ID = "awareness"
AWARENESS_TITLE = "Awareness"
SOURCE = "awareness"
# The wake turn's only tools (it runs over third-party text with no person present): past
# conversations, and reads of the watched accounts. A turn the user starts in the session has their
# usual tools (``scoped_toolsets``).
WAKE_TOOLSETS = ["session_search", "awareness_reads"]
READS_TOOLSET = "awareness_reads"
AUX_TASK = "awareness"
# On a chat's session row: Hermes posted awareness text there, so its history holds third-party data.
AWARENESS_DATA_KEY = "awareness_data"


@dataclass(frozen=True)
class Target:
    """Main Hermes's chat (``platform`` None) or a platform's home channel (its ``deliver`` value)."""

    platform: Optional[str] = None

    @property
    def chat(self) -> bool:
        return self.platform is None

    @property
    def label(self) -> str:
        return "Hermes chat" if self.chat else f"{self.platform} home channel"


def open_store() -> Any:
    from persistence_assembly import open_persistence, profile_scope

    return open_persistence(profile_scope(), eager=True)


def session_tip(store: Any) -> str:
    try:
        return str(store.lineage.tip(AWARENESS_SESSION_ID) or AWARENESS_SESSION_ID)
    except Exception:  # health: allow BLE001 -- an unreadable lineage keeps the root id
        logger.debug("awareness: lineage tip lookup failed", exc_info=True)
        return AWARENESS_SESSION_ID


def ensure_session(store: Any) -> str:
    """The awareness session's live tip, creating the root row on first use. It is a working thread:
    its words reach the user in main Hermes's chat or a home channel, so it belongs in no chat list.
    Every row of the lineage carries ``WORKING_THREAD_KEY`` (no listing or "N chats" count shows it)
    and is hidden (Desktop parks a hidden row it resolves by id off the sidebar, so opening or replying
    to it from the Inbox keeps it out too). A row from before this, or a continuation that did not
    inherit it, is stamped here each tick."""
    from persistence.conversation.sessions import WORKING_THREAD_KEY, NewSession
    from persistence.core.identity import SessionId

    if store.sessions.get(AWARENESS_SESSION_ID) is None:
        store.sessions.create(NewSession(session_id=SessionId(AWARENESS_SESSION_ID), source=SOURCE,
                                         model_config={WORKING_THREAD_KEY: SOURCE}))
        store.sessions.set_title(AWARENESS_SESSION_ID, AWARENESS_TITLE)
    tip = session_tip(store)
    rows = [(row_id, store.sessions.get(row_id)) for row_id in store.lineage.lineage(tip) or [tip]]
    for row_id, row in rows:
        if row is not None and WORKING_THREAD_KEY not in (row.model_config or {}):
            store.sessions.patch_model_config(row_id, {WORKING_THREAD_KEY: SOURCE})
    if not all(row is None or row.hidden for _, row in rows):
        store.sessions.set_hidden(tip, True)
    return tip


def aux_cost(store: Any, session_id: str) -> float:
    """Total recorded cost of this session lineage's ``awareness`` aux calls (triage + digest)."""
    usage = store.usage.auxiliary_usage_by_task(session_id).get(AUX_TASK)
    return float(getattr(usage, "estimated_cost_usd", 0.0) or 0.0) if usage is not None else 0.0


# The user row that opens a turn no person sent (a wake, the digest, a notice): stored like every
# wake prompt (``display_kind="hidden"``: no surface paints it, the model reads it), so each delivery is
# its own turn with its own time and never continues an earlier reply.
NOTE_TURN_PROMPT = ("[Awareness: Hermes itself posted the message below to the user, without a model turn. It is "
                    "Hermes's own text (not from any account), and what it offers the user is real.]")
WAKE_TURN_PROMPT = "[Awareness: Hermes checked the user's accounts; what it found and told them follows.]"
# display_metadata key on the row that opens each delivery: a surface that draws turns starts a new
# one there (Desktop's transcript: its own turn and time, never the last reply's "Worked for").
TURN_START_KEY = "awareness_turn_start"


def turn_opener(prompt: str) -> Any:
    """The hidden user row that opens a wake or a note as its own turn (a ``NewMessage``)."""
    from persistence.conversation.messages import NewMessage

    return NewMessage.from_live(
        {"role": "user", "content": prompt, "display_kind": "hidden", "display_metadata": {TURN_START_KEY: True}})


def append_to_turn(store: Any, session_id: str, text: str) -> None:
    """Add a line Hermes wrote (no model) to the turn the session is in, such as the choices under a
    wake's reply: the end of that turn, never a turn of its own."""
    from persistence.conversation.messages import NewMessage

    store.messages.append(session_id, NewMessage.from_live({"role": "assistant", "content": text}))


def append_note(store: Any, session_id: str, text: str) -> None:
    """Add a message Hermes composed without the main model (a notice, the digest) to the session as
    its own turn, so the next wake sees it was said."""
    from persistence.conversation.messages import NewMessage

    # One transaction: a tick's and the digest's notes never interleave, and no opener is left alone.
    store.messages.append_batch(session_id, [
        turn_opener(NOTE_TURN_PROMPT), NewMessage.from_live({"role": "assistant", "content": text})])


def _has_inbox_client(store: Any) -> bool:
    from cron.inbox import INBOX_DEFAULT_SOURCES, INBOX_MARKER
    from gateway.session_policy import SURFACE_GROUPS
    from persistence.conversation.sessions import SessionCountQuery

    # Sessions filed to the Inbox by some job, not counting the awareness session's own filing (which
    # happens when there is no home channel either, and must not pin delivery to the Inbox for good).
    for session_id in store.sessions.recent_model_config_key_ids(INBOX_MARKER, 20):
        row = store.sessions.get(session_id)
        if row is not None and row.source != SOURCE:
            return True
    # A chat of an Inbox surface: the canonical gateway stores Desktop's chats as ``source='local'``
    # with ``created_source='desktop'``, so the surface's labels match the creating surface too.
    surfaces = tuple(sorted({name for label in INBOX_DEFAULT_SOURCES for name in SURFACE_GROUPS.get(label, {label})}))
    query = SessionCountQuery(sources=(*surfaces, "local"), local_created_sources=surfaces)
    return store.sessions.count_sessions(query) > 0


def _home_platform() -> Optional[str]:
    try:
        from gateway.config import load_gateway_config
        config = load_gateway_config()
        for platform in config.platforms:
            if config.get_home_channel(platform) is not None:
                return str(platform.value)
        return None
    except Exception:  # health: allow BLE001 -- no readable gateway config means no home channel
        logger.debug("awareness: home channel lookup failed", exc_info=True)
        return None


def resolve_target(store: Any) -> Target:
    """The chat, when an Inbox client reads this profile or no home channel exists; else the first
    home channel."""
    if _has_inbox_client(store):
        return Target()
    return Target(platform=_home_platform())


def mark_awareness_chat(store: Any, chat_id: str) -> None:
    """Record on the chat's tip that its history now carries awareness data."""
    store.sessions.patch_model_config_at_tip(chat_id, {AWARENESS_DATA_KEY: True})


def post_to_main_chat(store: Any, text: str, *, headline: str, source: str, reason: str = "",
                      post_id: str = "") -> Optional[str]:
    """Post ``text`` into main Hermes's chat as its own message and index it for the Inbox; None once
    admitted, else why not (the caller keeps it to post again). ``post_id`` (the waiting row's id) is
    the admission's identity, so posting the same row again replays it instead of doubling it. ``reason``
    is triage's own words for why it mattered, kept on the Inbox row."""
    from bots.roster_probe import BOT_CHAT_TITLE
    from cron.inbox_messages import record_message
    from gateway.session_cron import post_to_bot_chat
    from hermes_constants import get_hermes_home

    from awareness import queue

    home = get_hermes_home().resolve()
    bound = queue.post_target(post_id) if post_id else ""
    # Marked before the post is admitted: a reply to the alert must already find the chat carrying
    # awareness data (``awareness.outward``), even when the producer stops right after admission.
    # The admission identity is per chat: the row is bound to its chat just before submitting, and a
    # retry goes there while it exists, so a title moved in between never doubles the post.
    binding = {}
    if post_id:
        attempt = uuid.uuid4().hex  # only this attempt may release a binding it acquires
        binding = {"target": bound or None,
                   "pin": lambda chat: queue.bind_post_target(post_id, chat, expected=bound, attempt=attempt),
                   "unpin": lambda chat: queue.unbind_post_target(post_id, chat, attempt)}
    error, chat_id = post_to_bot_chat(home, text, request_id=f"awareness-post:{post_id}" if post_id else None,
                                      before_post=lambda chat: mark_awareness_chat(store, chat), **binding)
    if error is not None:
        return error
    record_message(home, chat_title=BOT_CHAT_TITLE, session_id=chat_id, anchor_text=text, headline=headline,
                   source=source, reason=reason,
                   delivery_id=f"awareness-post:{post_id}" if post_id else "")
    return None


class _WorkerChat:
    """A managed worker's own bound store read as the session store the chat checks take: the
    compression lineage of the session it serves and the rows on it, each fetched through the owner's
    RPC (``RuntimeSessionStore``), never the canonical database."""

    def __init__(self, store: Any):
        from types import SimpleNamespace

        self._store = store
        self.lineage = SimpleNamespace(lineage=self._lineage)
        self.sessions = SimpleNamespace(get=self._get)

    def _lineage(self, session_id: str) -> tuple[str, ...]:
        return tuple(str(row_id) for row_id in self._store.get_compression_lineage(session_id) or ())

    def _get(self, session_id: str) -> Any:
        from types import SimpleNamespace

        from persistence.conversation.sessions import parse_model_config

        row = self._store.get_session(session_id)
        return None if row is None else SimpleNamespace(title=row.get("title"),
                                                        model_config=parse_model_config(row.get("model_config")))


def chat_store(persistence: Any, session_db: Any) -> Any:
    """The store the chat checks (``scoped_toolsets``, ``carries_awareness_data``) read for an agent
    built on ``persistence`` / ``session_db``: its storage interface handle, the one a writable SessionDB
    forwards to, or, in a managed worker, its own bound store read through the owner (``_WorkerChat``);
    else None (the session reads as an ordinary one)."""
    from agent.agent_init_session import stand_in_interface
    from agent.subagents.worker_ledger import bound_worker_store

    if persistence is not None:
        return persistence
    if (handle := stand_in_interface(session_db)) is not None:
        return handle
    bound = bound_worker_store()
    return _WorkerChat(bound) if bound is not None and session_db is bound else None


def _main_chat_of_a_watcher(store: Any, session_id: Optional[str]) -> bool:
    """``session_id`` is main Hermes's chat (any row of its lineage holds the canonical title, in the
    default profile) and that profile watches an account: the chat its wakes will land in."""
    from awareness.consent import watched_accounts
    from bots.roster_probe import BOT_CHAT_TITLE, is_main_profile
    from hermes_constants import get_hermes_home

    if not session_id or store is None or not is_main_profile(get_hermes_home()):
        return False
    rows = (store.sessions.get(row_id) for row_id in store.lineage.lineage(session_id) or (session_id,))
    return any(row is not None and row.title == BOT_CHAT_TITLE for row in rows) and bool(watched_accounts())


# Toolsets an explicit list opts into that the implicit (None) selection does not.
_IMPLICIT_ONLY_OPT_INS = frozenset({"kanban"})


def scoped_toolsets(store: Any, session_id: Optional[str], enabled: Optional[list[str]],
                    disabled: Optional[list[str]]) -> tuple[Optional[list[str]], Optional[list[str]], bool]:
    """``(enabled, disabled, direct)`` for an agent about to run ``session_id``, the one seam every
    surface's agent construction passes (agent.agent_init).

    Only the wake's own turn, the one written over untrusted mail, is read-only: ``run_wake`` asks
    for exactly ``WAKE_TOOLSETS``, sent directly (never behind the tool_search bridge). A turn the user
    starts in a chat whose history carries awareness data (main Hermes's chat once a wake or digest
    landed there, or the working thread itself) is an ordinary interactive turn on that surface, by
    Teknium's ruling: its usual toolsets, with approval for anything that goes out
    (awareness.outward), plus the reads of the watched accounts (``connector_read``, never deferred),
    so "reply to Dana" works and "what did she say exactly?" reads the original rather than the
    snippet. Main Hermes's chat has them from its first construction, before any wake landed: a
    cached agent is not rebuilt when one does. Any other session: as given."""
    if not (carries_awareness_data(store, session_id) or _main_chat_of_a_watcher(store, session_id)):
        return enabled, disabled, False
    if enabled is not None and sorted(enabled) == sorted(WAKE_TOOLSETS):
        return list(WAKE_TOOLSETS), None, True
    if enabled is None:
        # None selects every toolset outside the session-only ones, which the reads are: spelled out,
        # minus ``kanban``, whose explicit listing is an opt-in (tools.kanban_toolset_context) that the
        # implicit selection never makes. The reads are the only tools this adds.
        from tools.toolsets import TOOLSET_SESSION_PLATFORMS, get_all_toolsets

        enabled = [name for name in get_all_toolsets()
                   if name not in TOOLSET_SESSION_PLATFORMS and name not in _IMPLICIT_ONLY_OPT_INS]
    if READS_TOOLSET not in enabled:
        enabled = [*enabled, READS_TOOLSET]
    return enabled, disabled, False


def carries_awareness_data(store: Any, session_id: Optional[str]) -> bool:
    """Whether ``session_id``'s history holds awareness data: the working thread (its lineage's root is
    ``awareness``), or a chat Hermes posted awareness text into (any row of its compression lineage
    marked ``AWARENESS_DATA_KEY``: a continuation minted before the mark still counts)."""
    if not session_id or store is None:
        return False
    lineage = store.lineage.lineage(session_id) or (session_id,)
    if lineage[0] == AWARENESS_SESSION_ID:
        return True
    for row_id in lineage:
        row = store.sessions.get(row_id)
        if row is not None and (row.model_config or {}).get(AWARENESS_DATA_KEY):
            return True
    return False


def in_awareness_lineage(store: Any, session_id: Optional[str]) -> bool:
    """Whether ``session_id`` is the awareness session: its compression lineage's root is ``awareness``."""
    if not session_id or store is None:
        return False
    return (store.lineage.lineage(session_id) or (session_id,))[0] == AWARENESS_SESSION_ID
