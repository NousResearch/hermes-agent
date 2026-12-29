"""What the agent is told about inbound Google Chat content its sender did not type: a file that never
arrived, a message forwarded from elsewhere."""

from __future__ import annotations

import json
import re
from typing import Any

# Docs, Sheets, Slides and Drawings are not files until exported; shortcuts/folders share the prefix.
_GOOGLE_EDITOR_MIME_RE = re.compile(r"^application/vnd\.google-apps\.(document|spreadsheet|presentation|drawing)$")


def undelivered_attachment_note(attachment: dict[str, Any]) -> str:
    """Agent-visible note for an inbound attachment that never reached the cache. A Drive-picker
    share carries only a Drive id: ``media.download`` refuses it and the app cannot open the
    sender's Drive, so the agent is told to ask for an upload (or an export, for editor files)."""
    name = json.dumps(attachment.get("contentName") or "file", ensure_ascii=False)
    resource_name = (attachment.get("attachmentDataRef") or {}).get("resourceName")
    if (attachment.get("source") or "") != "DRIVE_FILE" or resource_name:
        return f"[The user attempted to send {name} but it could not be downloaded.]"
    ask = ("Ask them to export it (for example as PDF) and upload that file into the chat instead."
           if _GOOGLE_EDITOR_MIME_RE.match(str(attachment.get("contentType") or ""))
           else "Ask them to upload the file into the chat instead (paste or drag it in).")
    return (f"[The user shared Google Drive file {name}, but it was not downloaded: this app can't open "
            f"files shared from Google Drive. {ask}]")


def _inline(value: Any) -> str:
    """Author, space and file names are user-controlled: one line, no brackets."""
    return re.sub(r"[\r\n\[\]]+", " ", value).strip() if isinstance(value, str) else ""


def is_forward(meta: Any) -> bool:
    """Chat carries quote-replies and forwards in the same ``quotedMessageMetadata``; an absent
    ``quoteType`` is a reply."""
    return isinstance(meta, dict) and meta.get("quoteType") == "FORWARD"


def forwarded_message_note(msg: dict[str, Any]) -> str:
    """A forwarded message as the agent reads it (who and where from, the text, its file names), or ""
    when nothing was forwarded. The files stay with the source message, which the app may not be in."""
    meta = msg.get("quotedMessageMetadata") or {}
    if not is_forward(meta):
        return ""
    snapshot, source = (v if isinstance(v, dict) else {} for v in
                        (meta.get("quotedMessageSnapshot"), meta.get("forwardedMetadata")))
    sender, space = _inline(snapshot.get("sender")), _inline(source.get("spaceDisplayName"))
    header = f"Forwarded message{f' from {sender}' if sender else ''}{f' in {space}' if space else ''}"
    # formattedText keeps the URLs of labelled links, which the plain text drops.
    body = str(snapshot.get("formattedText") or snapshot.get("text") or "").strip()
    names = [_inline(a.get("contentName")) or "file" for a in snapshot.get("attachments") or [] if isinstance(a, dict)]
    files = f"Files (not downloaded): {', '.join(names)}" if names else ""
    if not body and not files:
        return f"[{header} is present but its content is not available]"
    return "\n".join(line for line in (f"[{header}]", body, files, "[End of forwarded message]") if line)
