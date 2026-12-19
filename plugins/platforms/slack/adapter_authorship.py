"""Slack text that joins the sender's message but is not theirs: kept out of ``@`` references.

The gateway expands ``@file:`` / ``@diff`` / ``@git:`` in the sender's own message, so anything the
adapter puts into that message on someone else's behalf must not carry a live reference:

* a member's display name and a user group's handle (``<!subteam^S…|@handle>``), picked by that
  member or the group's creator, including a reference split across the name and the sender's
  words next to it;
* a link preview, written by the linked page (a table the sender pasted stays theirs);
* a forwarded file, or another member's upload shared onto the message, whose text is its
  uploader's: it is handed over by path, never inlined;
* a file's name in an attachment notice, picked by its uploader.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agent.context_references import inert_references

try:
    from .adapter_forwarded import files_with_forwarded
except ImportError:  # pragma: no cover - plugin loaded outside package context
    from adapter_forwarded import files_with_forwarded  # type: ignore

#: A labelled special mention (``<!subteam^S…|@handle>``, ``<!here|@here>``): Slack fills in the label. No ``<``
#: inside (Slack sends it as ``&lt;``), so a token that never closes is scanned only up to the next one.
SPECIAL_LABEL_RE = re.compile(r"<![^<>|]*\|[^<>]*>")
#: A user mention, optionally labelled (``<@U123|alice>``); bounded the same way.
USER_MENTION_RE = re.compile(r"<@([A-Z0-9]+)(?:\|[^<>]*)?>")


def special_label_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in SPECIAL_LABEL_RE.finditer(text)]


def inert_special_labels(text: str) -> str:
    """``text`` with any ``@`` reference touching a labelled special mention made inert: a user group's
    handle is picked by whoever created the group, not by the sender. Command text keeps its raw
    ``<@U…>`` tokens, but its arguments can become a turn (``/queue``, ``/steer``), so it gets this too."""
    return inert_references(text, within=special_label_spans(text))


def splice_mentions(text: str, matches: list[re.Match], names: dict[str, str]) -> str:
    """``text`` with each ``USER_MENTION_RE`` match replaced by ``@`` + its member's resolved name. The
    member picks the name: ``file:notes.txt``, ``diff``, or ``file:`` next to the sender's ``notes.txt``
    must not become a reference, so every one touching an inserted name or a labelled special mention
    goes inert. Pieces are joined literally (as a ``re`` template ``dev\\ops`` raises, ``\\g<0>`` re-injects)."""
    pieces: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = length = 0
    for match in matches:
        mention = f"@{names[match.group(1)]}"
        pieces += [text[pos:match.start()], mention]
        length += match.start() - pos
        spans.append((length, length + len(mention)))
        length += len(mention)
        pos = match.end()
    pieces.append(text[pos:])
    text = "".join(pieces)
    spans += special_label_spans(text)
    return inert_references(text, within=spans)


def unfurl_part(att: dict, section: str, *shown: Any) -> str:
    """An unfurl's rendered ``section``. The linked page wrote a preview, not the sender: its ``@``
    references stay literal. A table the sender pasted (an attachment of table blocks and nothing
    else: none of the ``shown`` header/text/fallback/footer fields, no unfurled URL) stays theirs,
    like a top-level one."""
    preview = any(shown) or att.get("original_url") or att.get("app_unfurl_url")
    blocks = att.get("blocks") or []
    pasted_table = not preview and all(isinstance(b, dict) and b.get("type") == "table" for b in blocks)
    return section if pasted_table else inert_references(section)


def not_senders_file(event: dict) -> Callable[[int, dict], bool]:
    """Whether file ``i`` of ``files_with_forwarded(event files, attachments)`` is someone else's text:
    a forwarded file (past the event's own files, or matched by id, since the dedupe keeps the event's
    copy of a forwarded file), or another member's upload shared onto the message ("Share file").
    Such a file gets a path note only, never inlined."""
    own_files = sum(isinstance(f, dict) for f in event.get("files") or [])
    forwarded = {f.get("id") for f in files_with_forwarded(None, event.get("attachments")) if f.get("id")}
    sender = event.get("user")
    return lambda i, f: i >= own_files or f.get("id") in forwarded or f.get("user") not in (None, "", sender)


def attachment_label(file_obj: Optional[dict[str, Any]]) -> str:
    """Human label for a Slack file object in user-facing diagnostics. Its ``@`` is neutralized: a
    notice joins the turn text, which is read for ``@`` references, and the uploader picks the name."""
    return str((file_obj or {}).get("name") or (file_obj or {}).get("id") or "this attachment").replace("@", "_")


_GENERATED_PREVIEW_KEYS = ("is_msg_unfurl", "from_url", "original_url", "app_unfurl_url", "service_name")


def _generated_preview(attachment: dict) -> bool:
    return not attachment.get("is_share") and any(attachment.get(key) for key in _GENERATED_PREVIEW_KEYS)


def message_body_digest(message: dict) -> str:
    """Authored content only: previews are Slack's enrichment, file metadata is not a new upload.

    Keep blocks and authored cards, not just fallback text: changing either can summon the bot.
    Hash rather than retaining message text in the bounded ingress baseline.
    """
    authored = [att for att in message.get("attachments") or []
                if isinstance(att, dict) and not _generated_preview(att)]
    files = [f.get("id") if isinstance(f, dict) else f for f in message.get("files") or [] if f is not None]
    body = [message.get("text") or "", message.get("blocks") or [], authored, files]
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


@dataclass
class MessageBodyRecord:
    """One key's live observations, completed baseline and committed/held claims."""

    pending: dict[int, tuple[str, bool]] = field(default_factory=dict)
    completed: tuple[int, str] = (0, "")
    committed: bool = False

    def latest(self) -> tuple[int, str]:
        sequence = next(reversed(self.pending), 0)
        return (sequence, self.pending[sequence][0]) if sequence > self.completed[0] else self.completed

    def processed(self) -> bool:
        return self.committed or any(held for _, held in self.pending.values())


def _message_record(adapter, key: str) -> Optional[MessageBodyRecord]:
    return (getattr(adapter, "_active_message_bodies", {}).get(key)
            or getattr(adapter, "_message_history", {}).get(key)
            or getattr(adapter, "_claimed_history", {}).get(key))


class MessageBodyObservation:
    """Retain per-key state until every invocation exits, then bound completed history."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.key = ""
        self.sequence = 0
        # Fixtures may bypass __init__. Live records are bounded by handler coroutines,
        # not history capacity: evicting them while an owner can resume reopens the race.
        if not hasattr(adapter, "_active_message_bodies"):
            adapter._active_message_bodies = {}
        if not hasattr(adapter, "_message_history"):
            adapter._message_history = {}
        if not hasattr(adapter, "_claimed_history"):
            adapter._claimed_history = {}

    def __enter__(self):
        return self

    def remember(self, event: dict, team_id: str) -> None:
        ts = str(event.get("ts") or "")
        if not ts:
            return
        digest = message_body_digest(event)
        adapter = self.adapter
        self.key = adapter._workspace_event_id(team_id, ts)
        self.sequence = getattr(adapter, "_message_body_sequence", 0) + 1
        adapter._message_body_sequence = self.sequence
        if self.key not in adapter._active_message_bodies:
            adapter._active_message_bodies[self.key] = (
                adapter._message_history.pop(self.key, None)
                or adapter._claimed_history.pop(self.key, None) or MessageBodyRecord())
        adapter._active_message_bodies[self.key].pending[self.sequence] = (digest, False)

    def claim(self) -> None:
        if self.key:
            pending = self.adapter._active_message_bodies[self.key].pending
            pending[self.sequence] = (pending[self.sequence][0], True)

    def __exit__(self, exc_type, exc, traceback):
        if not self.key:
            return
        adapter = self.adapter
        record = adapter._active_message_bodies[self.key]
        digest, held = record.pending.pop(self.sequence)
        if exc_type is None:
            # Keep the newer completion here while any older invocation can still resume.
            if self.sequence > record.completed[0]:
                record.completed = (self.sequence, digest)
            record.committed |= held
        if not record.pending:
            del adapter._active_message_bodies[self.key]
            if record.completed[0] or record.committed:
                # Ignored-message churn must not evict committed claims.
                history = adapter._claimed_history if record.committed else adapter._message_history
                history[self.key] = record
                if len(history) > adapter._PROCESSED_MESSAGE_TS_MAX:
                    history.pop(next(iter(history)))


def remember_message_body(adapter, event: dict, team_id: str, observation=None) -> None:
    """Register before the first await; direct prefilter callers have no enclosing handler."""
    if observation is not None:
        observation.remember(event, team_id)
    else:
        with MessageBodyObservation(adapter) as observation:
            observation.remember(event, team_id)


def _cold_unfurl(event: dict, message: dict) -> bool:
    if not any(_generated_preview(att) for att in message.get("attachments") or [] if isinstance(att, dict)):
        return False
    edited = message.get("edited")
    edited_ts = str(edited.get("ts") or "") if isinstance(edited, dict) else ""
    outer_ts = str(event.get("event_ts") or event.get("ts") or "")
    # With no previous body, only a fresh edit marker evidences a user change. Keep this
    # fallback specific to unfurls: ordinary restart redeliveries still reconcile to their row.
    return not edited_ts or bool(outer_ts and outer_ts != message.get("ts") and edited_ts != outer_ts)


def _unchanged_body(adapter, event: dict, message: dict, key: str) -> bool:
    """Prefer observed or supplied bodies to the cold-cache timestamp guess."""
    digest = message_body_digest(message)
    record = _message_record(adapter, key)
    known = record.latest() if record is not None else None
    previous = event.get("previous_message")
    # A known body decides inequality too. A missing/stale marker is not evidence against it.
    if known is not None:
        return digest == known[1]
    if isinstance(previous, dict) and any(k in previous for k in ("text", "blocks", "attachments", "files")):
        return digest == message_body_digest(previous)
    return _cold_unfurl(event, message)


def normalize_changed_message(adapter, event: dict, payload: Optional[dict] = None) -> Optional[dict]:
    """Normalize an edit, dropping already-routed messages and unchanged authored bodies."""
    updated = event.get("message")
    if not isinstance(updated, dict):
        return None
    message = dict(updated)
    for key in ("channel", "channel_type", "team", "team_id"):
        if not message.get(key) and event.get(key):
            message[key] = event[key]
    ts = str(message.get("ts") or "")
    team = adapter._event_team_id(message, payload, install_set=getattr(adapter, "_team_clients", None))
    key = adapter._workspace_event_id(team, ts)
    record = _message_record(adapter, key)
    if ts and record is not None and record.processed():
        return None
    if _unchanged_body(adapter, event, message, key):
        return None
    edited = message.get("edited")
    edited_ts = str(edited.get("ts") or "") if isinstance(edited, dict) else ""
    outer_ts = str(event.get("ts") or "")
    changed_ts = (str(event.get("event_ts") or edited_ts or "")
                  or (outer_ts if outer_ts != ts else "") or (f"{ts}:changed" if ts else ""))
    if changed_ts:
        message["_slack_changed_event_ts"] = changed_ts
    return message
