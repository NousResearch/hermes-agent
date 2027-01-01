"""What the agent is told about an inbound Google Chat attachment it did not receive."""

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
