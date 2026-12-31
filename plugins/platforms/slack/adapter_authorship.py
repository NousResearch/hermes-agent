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

import re
from typing import Any, Callable, Optional

from agent.context_references import inert_references, parse_context_references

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


def strip_own_mention(text: str, bot_uid: str) -> str:
    """``text`` without our ``<@bot_uid>`` tokens. Text the sender did not write (a forward, a link preview)
    is already literal here, but cutting a token out of ``@<@U…>diff`` would join a new ``@`` reference:
    one that starts only after the cut goes inert, with any other inside its value; one that was whole
    before it stays as it was."""
    token = f"<@{bot_uid}>"
    stripped = text.replace(token, "")
    if stripped == text:
        return text
    whole = {ref.start - text.count(token, 0, ref.start) * len(token) for ref in parse_context_references(text)}
    joined = [(ref.start, ref.end) for ref in parse_context_references(stripped) if ref.start not in whole]
    return inert_references(stripped, within=joined) if joined else stripped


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
