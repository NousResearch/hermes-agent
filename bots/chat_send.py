"""``message_agent`` in an ordinary chat: reach another of the user's own chats (``chat``), or a teammate or
another connected machine the way a Bot Chat does (``target``).

Opt-in (``gateway.chat_messages``) and decided once per chat: a chat that started without the tool keeps its
tool list, so turning the key on never costs a running conversation its prompt cache. Such a chat still
receives messages.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from bots import chat_mailbox as box

logger = logging.getLogger(__name__)

_CANDIDATES = 8
# A running chat reads its messages between steps: this long is worth waiting to say "delivered", not "queued".
_LANDING_SECONDS = 3.0
_POLL_SECONDS = 0.25


def schema_params() -> dict:
    return {
        "type": "object",
        "properties": {
            "chat": {"type": "string", "description": "Title or id of one of the user's other chats."},
            "target": {"type": "string", "description": "Instead of chat: an agent name, '<peer>/<agent>' or "
                                                        "'<handle>@<connection>'. Its reply wakes you later."},
            "message": {"type": "string", "description": "Written by you and self-contained: the reader sees none of "
                                                         "this chat."},
            "wake": {"type": "boolean", "description": "Start a turn in an idle chat now. Default: it reads the "
                                                       "message at its next turn."},
            "wait_seconds": {"type": "integer", "description": f"Ask and wait for the answer, 1-{box.WAIT_MAX_SECONDS}. "
                                                               "Wakes an idle chat. A later answer still arrives."},
            "notify_when_done": {"type": "boolean", "description": "Send nothing; tell this chat once when that chat "
                                                                   "goes idle."},
        },
        "required": [],
    }


def description() -> str:
    return ("Message another of the user's own chats, when they ask for it or it clearly needs to know. The result "
            "says whether it was read, queued or woke the chat; never resend. A title that fits several chats "
            "returns them: pick one or ask.")


def has_tool(agent: Any) -> bool:
    """Whether this ordinary chat carries the tool. The first answer stands for the chat's life: a later process
    reads it from the tool list saved with the session."""
    decided = getattr(agent, "_chat_messages_tool", None)
    if decided is None or decided[0] != agent.session_id:
        decided = agent._chat_messages_tool = (agent.session_id, _starts_with_tool(agent))
    return decided[1] and box.enabled()


def _starts_with_tool(agent: Any) -> bool:
    if not box.enabled() or not box.is_private_chat(agent):
        return False
    row = agent.persistence.sessions.get(agent.session_id)
    saved = row.tool_pin if isinstance(row.tool_pin, dict) else {}
    names = {(tool.get("function") or {}).get("name") for tool in saved.get("tools") or [] if isinstance(tool, dict)}
    return row.message_count == 0 or "message_agent" in names


def _result(**fields: Any) -> str:
    return json.dumps(fields, ensure_ascii=False)


def _chat_line(entry: Any) -> dict[str, Any]:
    row = entry.session
    active = time.strftime("%Y-%m-%d %H:%M", time.localtime(entry.last_active)) if entry.last_active else None
    return {"id": str(row.session_id), "title": row.title or "untitled", "last_active": active, "folder": row.cwd}


def find_chat(store: Any, name: str, own: str) -> tuple[Any, list[Any]]:
    """``(the one chat *name* means or None, the candidates)``: an exact id, an exact title, else a part of a
    title. Never a guess between several."""
    from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
    query = SessionQuery(order=SessionOrder.LAST_ACTIVE, sources=tuple(sorted(box.PRIVATE_SOURCES)),
                         exclude_oneshot_runs=True)
    chats = [e for e in store.sessions.list_sessions(query, SessionWindow(limit=None), compact_rows=True,
                                                     include_preview=False)
             if box.is_private_row(e.session) and box.chat_key(store, e.session.session_id) != own]
    want = " ".join(name.split()).casefold()

    def title(entry: Any) -> str:
        return " ".join(str(entry.session.title or "").split()).casefold()
    for fits in (lambda e: name in (e.session.session_id, e.lineage_root_id, *e.lineage_ids),
                 lambda e: title(e) == want, lambda e: want in title(e)):
        matches = [e for e in chats if fits(e)]
        if matches:
            return (matches[0], matches) if len(matches) == 1 else (None, matches)
    return None, []


_REFUSALS = {
    "wait_cycle": "That chat is already waiting, directly or through others, for an answer from this one: both would "
                  "wait forever. Nothing was sent. Send it without wait_seconds, or finish your turn.",
}


def _not_sent(exc: Exception, home: Path, chat: str, message_id: str) -> str | None:
    """Why nothing was sent, or None when the connection broke after the message was filed."""
    with box.locked(home) as base:
        if any(r["id"] == message_id for r in box.records(base, chat)):
            return None
    detail = str((getattr(exc, "data", None) or {}).get("detail") or "")
    return _REFUSALS.get(detail) or f"Not reachable, nothing was sent: {detail or exc}."


_PARKED = {"waiting_approval": " It is waiting for the user to approve something.",
           "waiting_clarify": " It is waiting for the user to answer a question."}


def _hint(answer: dict[str, Any], record_wakes: bool) -> dict[str, Any]:
    """The receipt of a message that did not have to be waited for."""
    if answer["woke"]:
        return {"status": "woke", "detail": "It was idle; a turn started to handle the message."}
    if answer["state"] == "idle":
        return {"status": "queued", "detail": "That chat is idle and reads it at its next turn. Nothing was started."}
    later = "a new turn starts for it" if record_wakes else "it is read at the chat's next turn"
    parked = _PARKED.get(answer["state"], "")
    return {"status": "queued", "detail": f"That chat is working and has not read it yet.{parked} It reads it between "
                                          f"steps; if its turn ends first, {later}."}


def _wait(agent: Any, home: Path, own: str, ask_id: str, seconds: int) -> dict[str, Any] | None:
    deadline, last_touch = time.monotonic() + seconds, time.monotonic()
    try:
        while time.monotonic() < deadline and not getattr(agent, "_interrupt_requested", False):
            if reply := box.answer_to(home, own, ask_id):
                return reply
            if time.monotonic() - last_touch > 20:
                agent._touch_activity("waiting for an answer from another chat")
                last_touch = time.monotonic()
            time.sleep(_POLL_SECONDS)
        return box.answer_to(home, own, ask_id)
    finally:
        try:
            box.end_wait(home, own)
        except OSError:  # the wait lapses by itself; the answer must still be returned
            logger.warning("Could not end the wait of chat %s", own, exc_info=True)


def message_chat(agent: Any, chat: str, message: str, wake: bool, wait_seconds: int, notify_when_done: bool) -> str:
    """Send one message (or one question, or one "tell me when it is done") and say what really happened to it."""
    from agent.bot_chain import admit_send
    from agent.peer_messages import render
    from bots.dm_delivery import MESSAGE_MAX_CHARS, _err
    from bots.live_delivery import _authority_rpc

    if getattr(agent, "_turn_origin", None) or not has_tool(agent):
        return _err("Messaging other chats is not available in this session. Do not retry.")
    if not notify_when_done and not message.strip():
        return _err("message is required.")
    if len(message) > MESSAGE_MAX_CHARS:
        return _err(f"message too long ({len(message)} > {MESSAGE_MAX_CHARS} characters). Share a file path instead.")
    store = agent.persistence
    home, own = Path(store.scope.profile_dir), box.chat_key(store, agent.session_id)
    found, candidates = find_chat(store, chat.strip(), own)
    if found is None:
        problem = "Several chats fit; name one by id or ask the user." if candidates else "No other chat has that title or id."
        return _result(error=problem + " Nothing was sent.", chats=[_chat_line(e) for e in candidates[:_CANDIDATES]])
    other = box.chat_key(store, found.session.session_id)
    kind = "watch" if notify_when_done else "ask" if wait_seconds > 0 else "message"
    body = message if kind != "watch" else "notify when done"
    admission = admit_send(agent, [f"chat:{other}"], body)
    if refusal := admission.refusal or admission.refused.get(f"chat:{other}"):
        return _err(refusal)
    wait_seconds = min(max(wait_seconds, 0), box.WAIT_MAX_SECONDS) if kind == "ask" else 0
    message_id = uuid.uuid4().hex[:12]
    profile = home.name if home.parent.name == "profiles" else "default"
    try:
        answer = _authority_rpc(home, "chat_message.send", dict(
            profile=profile, id=message_id, sender=own, to=other, kind=kind, body=body, wake=wake,
            hops=max(admission.hop, 1), wait_seconds=wait_seconds))
    except Exception as exc:  # health: allow BLE001 -- every failure is answered from what the mailbox holds
        problem = _not_sent(exc, home, other, message_id)
        if problem is None:
            return _result(status="queued", id=message_id, detail="Filed for that chat, but the gateway did not confirm "
                                                                  "what happens next. Do not resend.")
        admission.release(f"chat:{other}")
        return _err(problem)
    other = answer["chat"]  # the id the gateway filed it under
    receipt = {"chat": answer["title"], "chat_id": other, "id": message_id}
    if kind == "watch":
        idle = answer["state"] == "idle"
        return _result(status="already_idle" if idle else "watching", **receipt, detail=(
            "That chat is not working now; no notice will come." if idle else
            "You get one message when it goes idle. Do not wait or poll; finish your turn."))
    if kind == "ask":
        reply = _wait(agent, home, own, message_id, wait_seconds)
        if reply is not None:
            return _result(status="answer", **receipt, answer=render(box.peer_message({**reply, "question": ""})))
        where = ("That chat is still busy with something else and answers this next, in a turn of its own."
                 + _PARKED.get(answer["state"], "") if box.is_waiting(home, other, message_id) else "It is working on it.")
        return _result(status="no_answer_yet", **receipt, detail=f"No answer within {wait_seconds} s. {where} The answer is "
                                                                 "delivered to this chat when it comes. Do not ask again.")
    if answer["state"] != "idle" and not answer["woke"]:
        deadline = time.monotonic() + _LANDING_SECONDS
        while time.monotonic() < deadline:
            if not box.is_waiting(home, other, message_id):
                return _result(status="delivered", **receipt, detail="That chat is working and has it in front of it now.")
            time.sleep(_POLL_SECONDS)
    return _result(**_hint(answer, wake), **receipt)
