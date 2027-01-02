"""Messages waiting for one of the user's own chats, and the rule for which chats may take part.

A message is one file under ``<profile>/runtime/chat_messages/<chat>/`` from the moment it is accepted until the
receiving chat's saved history contains it (:func:`drop_saved`, the only place that removes a read message), so no
restart, failed save or turn that ends early loses it, and none shows it twice. The gateway writes them (``gateway/session_chat_messages.py``); the receiving agent reads
them between its work steps and at the start of its turn (:func:`receive`).

Only private chats take part: the ones the user opens in the CLI, TUI, Desktop or Webapp. A chat other
people can write in, or whose owner Hermes cannot prove, is neither a sender nor a target
(:func:`is_private_row`).
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from hermes_cli.active_sessions import _FileLock
from hermes_dir_acl import make_user_dir
from session_rules.agent_message_view import ASK_NOTE
from utils import atomic_json_write

logger = logging.getLogger(__name__)

# One chat's unread messages; the next one is refused and the sender told, never an older one dropped.
INBOX_MAX = 50
WAIT_MAX_SECONDS = 300
_WAITS = "waits.json"

# Record ``status``: unread, or handed to the chat's input queue as a turn of its own. Only a ``message``, an
# ``answer`` or a ``notice`` is read by a turn that runs for something else (``_READABLE``). An ``ask`` always gets
# its own turn, so that turn's reply answers it and nothing else; a ``watch`` is never shown to the chat it is about.
QUEUED, WOKEN = "queued", "woken"
_READABLE = frozenset({"message", "answer", "notice"})
# How much of a question comes back with an answer the asking chat no longer waits for.
_QUESTION_CHARS = 500

PRIVATE_SOURCES = frozenset({"local", "cli", "tui", "gui", "desktop"})
PRIVATE_SURFACES = frozenset({"cli", "tui", "gui", "desktop"})


def enabled() -> bool:
    """``gateway.chat_messages`` of the current profile."""
    from hermes_cli.config import cfg_get, load_config_readonly
    return cfg_get(load_config_readonly(), "gateway", "chat_messages", default=False) is True


def is_private_row(row: Any) -> bool:
    """Whether a stored session is a chat the user opened for themselves. An allowlist: messaging chats, hosted
    rooms, API, cron, Kanban and subagent sessions all carry another source. Hidden rows are Bot Chats and the
    member sessions of a Desktop group chat."""
    from persistence.conversation.sessions import CANONICAL_BOT_CHAT_TITLE
    title = str(row.title or "")
    return (row.source in PRIVATE_SOURCES and row.created_source in PRIVATE_SURFACES | {None}
            and not row.hidden and not row.archived
            and title != CANONICAL_BOT_CHAT_TITLE and not title.startswith("Group: "))


def is_private_chat(agent: Any) -> bool:
    """Whether *agent* runs one of those chats itself: not a subagent, and not a fork that shares its id."""
    if getattr(agent, "_delegate_depth", 0) or getattr(agent, "platform", None) not in PRIVATE_SURFACES:
        return False
    store, session_id = getattr(agent, "persistence", None), getattr(agent, "session_id", None)
    if store is None or not session_id:
        return False
    row = store.sessions.get(session_id)
    return row is not None and is_private_row(row)


def chat_key(store: Any, session_id: str) -> str:
    """The id a chat keeps across compression and reset: what its messages are filed under. The one gateway adoption
    gives it: a chat compressed before the gateway knew it is named by its newest segment."""
    return str(store.bindings.lineage_owner(store.lineage.tip(session_id)))


def root(home: Path | str) -> Path:
    return Path(home) / "runtime" / "chat_messages"


@contextmanager
def locked(home: Path | str) -> Iterator[Path]:
    """Every read-then-write of the mailbox happens under this one lock, across processes."""
    base = root(home)
    make_user_dir(base.parent, parents=True, exist_ok=True)
    make_user_dir(base, mode=0o700, exist_ok=True)
    with _FileLock(base / ".lock"):
        yield base


def _box(base: Path, chat: str) -> Path:
    if not chat or chat in (".", "..") or "/" in chat or "\\" in chat:
        raise ValueError("not a chat id")
    return base / chat


def records(base: Path, chat: str) -> list[dict[str, Any]]:
    """The chat's records, oldest first. An unreadable file is logged and left alone."""
    found = []
    for path in _box(base, chat).glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            found.append((record["sent_at"], record["id"], record))
        except FileNotFoundError:
            continue
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Skipping unreadable chat message %s (%s)", path, exc)
    return [record for _at, _id, record in sorted(found, key=lambda item: item[:2])]


def write(base: Path, record: dict[str, Any]) -> None:
    box = _box(base, record["to"])
    make_user_dir(box, mode=0o700, exist_ok=True)
    atomic_json_write(box / f"{record['id']}.json", record, indent=None, fsync_dir=True, mode=0o600)


def remove(base: Path, record: dict[str, Any]) -> None:
    (_box(base, record["to"]) / f"{record['id']}.json").unlink(missing_ok=True)


def is_waiting(home: Path | str, chat: str, message_id: str) -> bool:
    """Whether *message_id* is still unread by *chat*."""
    with locked(home) as base:
        return any(r["id"] == message_id and r["status"] == QUEUED for r in records(base, chat))


def in_history(store: Any, session_id: str, message_id: str) -> bool:
    """Whether the saved history a chat goes on from contains the message, also where a compaction has since put a
    summary in the row's place. *session_id* is the chat's present session: what it held before a reset is gone for
    it. Not what a turn holds in memory and could not save."""
    return store.messages.has_agent_message(store.lineage.lineage(store.lineage.tip(session_id)), message_id)


def drop_saved(store: Any, session_id: str, found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove those of *found* that the saved history of the chat now at *session_id* contains; returns the others."""
    saved = [r for r in found if in_history(store, session_id, r["id"])]
    if saved:
        with locked(store.scope.profile_dir) as base:
            for record in saved:
                remove(base, record)
    return [r for r in found if r not in saved]


# Who waits on whom


def waits(base: Path) -> dict[str, dict[str, Any]]:
    """``{asking chat: {"on": chat, "id": ask id, "until": epoch}}`` without the lapsed ones."""
    try:
        stored = json.loads((base / _WAITS).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except ValueError:
        logger.warning("Chat waits file is unreadable; starting over")
        return {}
    return {chat: wait for chat, wait in stored.items() if wait["until"] > time.time()}


def set_wait(base: Path, chat: str, wait: Optional[dict[str, Any]]) -> None:
    current = waits(base)
    current.pop(chat, None)
    if wait is not None:
        current[chat] = wait
    atomic_json_write(base / _WAITS, current, indent=None, mode=0o600)


def would_deadlock(base: Path, asking: str, target: str) -> bool:
    """Whether *target* already waits, directly or through other chats, on *asking*."""
    current, seen = waits(base), set()
    while target in current and target not in seen:
        seen.add(target)
        target = current[target]["on"]
        if target == asking:
            return True
    return False


def answer_to(home: Path | str, chat: str, ask_id: str) -> Optional[dict[str, Any]]:
    """The answer to *ask_id*, if it is there. It stays in the mailbox until the tool result it is returned in is
    saved."""
    with locked(home) as base:
        return next((r for r in records(base, chat) if r.get("answers") == ask_id and r["status"] == QUEUED), None)


def end_wait(home: Path | str, chat: str) -> None:
    with locked(home) as base:
        set_wait(base, chat, None)


# The receiving agent


def peer_message(record: dict[str, Any]):
    from agent.peer_messages import PeerMessage
    body = record["body"]
    if record["kind"] == "ask":
        body += f"\n\n{ASK_NOTE}"
    elif question := record.get("question"):
        more = "..." if len(question) > _QUESTION_CHARS else ""
        body = f"Answer to your earlier question \"{question[:_QUESTION_CHARS]}{more}\":\n\n{body}"
    return PeerMessage(record["id"], f"chat \"{record['from_title']}\"", body)


def _held(messages: list, record: dict[str, Any]) -> bool:
    """Whether the turn already works with the message, saved or not."""
    from session_rules.agent_message_view import carries_agent_message
    return any(carries_agent_message(m.get("role"), m.get("content"), m.get("display_kind"),
                                     m.get("tool_name") or m.get("name"), record["id"]) for m in reversed(messages))


def _unread(agent: Any) -> list[dict[str, Any]]:
    """*agent*'s messages that its saved history does not contain. One ``stat`` while nobody on this profile has
    ever sent one."""
    store = getattr(agent, "persistence", None)
    if store is None or getattr(agent, "_turn_origin", None) or getattr(agent, "_delegate_depth", 0):
        return []
    home = Path(store.scope.profile_dir)
    if not root(home).is_dir() or not agent.session_id:
        return []
    chat = chat_key(store, agent.session_id)
    if not _box(root(home), chat).is_dir():
        return []
    with locked(home) as base:
        unread = [r for r in records(base, chat) if r["status"] == QUEUED and r["kind"] in _READABLE]
    return drop_saved(store, agent.session_id, unread) if unread and enabled() and is_private_chat(agent) else []


def after_save(agent: Any) -> None:
    """A save of *agent*'s transcript succeeded: what it took from the mailbox and is in the history now leaves it.
    Called after every save, so one that failed at the start of a turn is made up for by any later one."""
    try:
        agent._chat_messages_taken = drop_saved(agent.persistence, agent.session_id, agent._chat_messages_taken)
    except Exception:  # health: allow BLE001 -- the files stay and are looked at again at the next save or turn
        logger.warning("Could not settle read chat messages", exc_info=True)


def receive_at_turn_start(agent: Any, messages: list) -> None:
    """Put waiting messages before this turn's own prompt, each as its own row."""
    from agent.peer_messages import message_row
    agent._chat_messages_at_start, agent._chat_messages_taken = [], []
    try:
        unread = _unread(agent)
        rows = [message_row(peer_message(r)) for r in unread if not _held(messages, r)]
        messages.extend(rows)
        agent._chat_messages_taken, agent._chat_messages_at_start = unread, [row["content"] for row in rows]
    except Exception:  # health: allow BLE001 -- a broken mailbox must not stop the user's own turn
        logger.warning("Could not read waiting chat messages", exc_info=True)


def unsaved_in(agent: Any, messages: list) -> bool:
    """Whether *messages* hold rows from the mailbox that no save has written yet."""
    return any(_held(messages, r) for r in getattr(agent, "_chat_messages_taken", None) or [])


def before_codex_prompt(agent: Any, prompt: Any) -> Any:
    """*prompt* with the messages this turn started with in front of it: a Codex app-server thread is sent the
    prompt only, never the rows stored before it."""
    notes = "\n\n".join(getattr(agent, "_chat_messages_at_start", None) or [])
    if not notes:
        return prompt
    return f"{notes}\n\n{prompt}" if isinstance(prompt, str) else [{"type": "text", "text": notes}, *prompt]


def receive(agent: Any, messages: list) -> None:
    """Between two work steps: land waiting messages after the newest tool result and save them. One the running
    turn cannot take yet stays unread in the mailbox."""
    from agent.peer_messages import append_pending, deliver_to_running
    from session_rules.recovery import trailing_tool_run_has_receipt
    try:
        if not trailing_tool_run_has_receipt(messages):
            return
        unread = _unread(agent)
        if not unread:
            return
        from agent.bot_chain import on_peer_message
        for record in unread:
            if not _held(messages, record) and deliver_to_running(agent, peer_message(record)):
                on_peer_message(agent, record)
        append_pending(agent, messages)
        agent._chat_messages_taken = [r for r in unread if _held(messages, r)]
        agent._flush_messages_to_session_db(messages)
    except Exception:  # health: allow BLE001 -- a broken mailbox must not stop the running turn
        logger.warning("Could not deliver waiting chat messages", exc_info=True)
