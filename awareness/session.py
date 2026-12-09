"""The profile's one long-lived awareness session, and where what it says reaches the user.

Every wake resumes the same conversation (root id ``awareness``, titled ``Awareness``; compression
moves it onto a continuation, so the live tip is read each time). Its own history is its memory of
what it already told the user and what they declined.

Where it speaks: a named profile that is a Bot Mode bot posts into its canonical Bot Chat as its own
message (never the default profile, the user's main Hermes, even when Bot Mode gave it a Bot Chat);
else the profile's Inbox when it has an Inbox client (a Desktop/Web session,
or an Inbox item already filed); else the first platform with a home channel; else the Inbox anyway
(Desktop and the Web app list it whenever they connect). Filing marks the awareness session itself as
the unread Inbox item, so the user opens one thread, not one item per wake.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

__all__ = ["AWARENESS_SESSION_ID", "AWARENESS_TITLE", "Target", "append_note", "aux_cost",
           "ensure_session", "file_to_inbox", "open_store", "resolve_target", "session_tip"]

logger = logging.getLogger(__name__)

AWARENESS_SESSION_ID = "awareness"
AWARENESS_TITLE = "Awareness"
SOURCE = "awareness"
# The wake turn's only tools (it runs over third-party text with no person present): past
# conversations, and reads of the watched accounts. A turn the user starts in the session has their
# usual tools (``scoped_toolsets``).
WAKE_TOOLSETS = ["session_search", "awareness_reads"]
READS_TOOLSET = "awareness_reads"
AUX_TASK = "awareness"


@dataclass(frozen=True)
class Target:
    """``inbox`` (``platform`` None), the profile's own Bot Chat (``bot-chat``) or a platform's home
    channel. ``platform`` is the job's ``deliver`` value for every target but the Inbox."""

    platform: Optional[str] = None

    @property
    def inbox(self) -> bool:
        return self.platform is None

    @property
    def bot_chat(self) -> bool:
        from cron.scheduler_delivery import BOT_CHAT_PLATFORM

        return self.platform == BOT_CHAT_PLATFORM

    @property
    def label(self) -> str:
        if self.inbox:
            return "Inbox"
        return "Bot Chat" if self.bot_chat else f"{self.platform} home channel"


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
    its words reach the user in the Inbox, a Bot Chat or a home channel, so it belongs in no chat list.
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
        NewMessage.from_live({"role": "user", "content": NOTE_TURN_PROMPT, "display_kind": "hidden"}),
        NewMessage.from_live({"role": "assistant", "content": text})])


def file_to_inbox(store: Any, session_id: str, text: str) -> None:
    from cron.inbox import INBOX_MARKER, PREVIEW_CHARS

    preview = " ".join(str(text or "").split())[:PREVIEW_CHARS]
    tip = store.sessions.patch_model_config_at_tip(session_id, {INBOX_MARKER: {
        "job_id": AWARENESS_SESSION_ID, "job_name": AWARENESS_TITLE, "delivered_at": time.time(),
        "preview": preview}})
    store.sessions.set_read(tip or session_id, False)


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


def _speaks_in_bot_chat(store: Any) -> bool:
    """A named profile that is a Bot Mode bot and has its canonical Bot Chat (titled exactly ``Bot
    Chat``; ``get_by_title`` skips a retired one). The default profile, the user's main Hermes, never
    does: it speaks in the Inbox even when Bot Mode gave it a Bot Chat."""
    from bots.roster_probe import BOT_CHAT_TITLE, is_bot_profile
    from hermes_constants import get_hermes_home

    return is_bot_profile(get_hermes_home()) and store.sessions.get_by_title(BOT_CHAT_TITLE) is not None


def post_to_bot_chat(store: Any, text: str) -> Optional[str]:
    """Post ``text`` into this bot's canonical Bot Chat as its own (``assistant``) message, with no
    turn: the user's reply there is an ordinary Bot Chat turn in their own words, and the awareness
    text it answers stays the bot's earlier message. None once admitted, else why not."""
    from bots.roster_probe import BOT_CHAT_TITLE
    from gateway.session_cron import deliver_to_local_chat
    from hermes_constants import get_hermes_home

    row = store.sessions.get_by_title(BOT_CHAT_TITLE)
    if row is None:
        return "this profile has no Bot Chat"
    return deliver_to_local_chat(get_hermes_home(), store.lineage.tip(row.session_id), text, as_bot=True)


def resolve_target(store: Any) -> Target:
    """Bot Chat for a named profile that is a Bot Mode bot, else the Inbox when a client reads it (the
    default profile always lands here or below, Bot Chat or not), else the first home channel, else
    the Inbox anyway."""
    from cron.scheduler_delivery import BOT_CHAT_PLATFORM

    if _speaks_in_bot_chat(store):
        return Target(platform=BOT_CHAT_PLATFORM)
    if _has_inbox_client(store):
        return Target()
    return Target(platform=_home_platform())


def scoped_toolsets(store: Any, session_id: Optional[str], enabled: Optional[list[str]],
                    disabled: Optional[list[str]]) -> tuple[Optional[list[str]], Optional[list[str]], bool]:
    """``(enabled, disabled, direct)`` for an agent about to run ``session_id``, the one seam every
    surface's agent construction passes (agent.agent_init).

    Only the wake's own turn, the one written over untrusted mail, is read-only: ``run_wake`` asks
    for exactly ``WAKE_TOOLSETS``, sent directly (never behind the tool_search bridge). A turn the user
    starts in the awareness session (its lineage's root is ``awareness``, whatever the row's
    ``source``: the Desktop bind relabels it) is an ordinary interactive turn on that surface, by
    Teknium's ruling: its usual toolsets and approvals for anything that goes out, plus the reads of
    the watched accounts (``connector_read``, never deferred), so "reply to Dana" works and "what did
    she say exactly?" reads the original rather than the snippet. The mail stays quoted as untrusted
    data in the history (agent.tool_dispatch_helpers). Any other session: as given."""
    if not in_awareness_lineage(store, session_id):
        return enabled, disabled, False
    if enabled is not None and sorted(enabled) == sorted(WAKE_TOOLSETS):
        return list(WAKE_TOOLSETS), None, True
    if enabled is None:
        # None selects every toolset outside the session-only ones, which the reads are: spelled out.
        from tools.toolsets import TOOLSET_SESSION_PLATFORMS, get_all_toolsets

        enabled = [name for name in get_all_toolsets() if name not in TOOLSET_SESSION_PLATFORMS]
    if READS_TOOLSET not in enabled:
        enabled = [*enabled, READS_TOOLSET]
    return enabled, disabled, False


def in_awareness_lineage(store: Any, session_id: Optional[str]) -> bool:
    """Whether ``session_id`` is the awareness session: its compression lineage's root is ``awareness``."""
    if not session_id or store is None:
        return False
    return (store.lineage.lineage(session_id) or (session_id,))[0] == AWARENESS_SESSION_ID
