"""File names derived from a session id.

A session id is an opaque key: an imported export or an older release may hold one shaped like a path (``../x``, ``/x``, ``a/b``). Request dumps, rescued transcripts and the Markdown, QMD and trace exports take their names from here, so they stay directly in the folder the caller chose.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path


def safe_session_filename_component(session_id: str) -> str:
    """Path-safe component for a (possibly untrusted ``X-Hermes-Session-Id``) ID: non ``[A-Za-z0-9_-]`` → ``_``,
    capped, plus a content hash when changed so distinct IDs cannot collide."""
    raw = str(session_id or "").strip()
    sanitized = re.sub(r"[^\w-]", "_", raw).strip("._")[:96] or "session"
    if raw and sanitized == raw:
        return sanitized
    return f"{sanitized}_{hashlib.sha256(raw.encode('utf-8', errors='surrogatepass')).hexdigest()[:12]}"


def session_file_stem(session_id: str) -> str:
    """*session_id* itself while it is a single path component on this host (existing file names stay as they
    are), else its ``safe_session_filename_component``. On Windows ``a:b`` names a stream of a file ``a``."""
    name = f"{session_id}.json"
    plain = Path(name).name == name and not (os.name == "nt" and ":" in name)
    return session_id if plain else safe_session_filename_component(session_id)
