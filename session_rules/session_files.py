"""File names derived from a session id.

A session id is an opaque key: an imported export or an older release may hold one shaped like a path (``../x``, ``/x``, ``a/b``). Request dumps, rescued transcripts and the Markdown, QMD and trace exports take their names from here, so they stay directly in the folder the caller chose.

An id that cannot be used as it is gets a generated name ending in ``~`` and a hash. An id that holds ``~`` and a hash anywhere is never used as it is, so a generated name cannot be another session's id.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

_GENERATED = re.compile(r"~[0-9a-f]{12}", re.IGNORECASE)  # some file systems ignore case
# UTF-8 bytes. With the 13-byte ending and the longest addition (a 60-character title in an export) it fits in 255.
_READABLE_BYTES = 177


def _generated_name(session_id: str) -> str:
    readable = re.sub(r"[^\w-]", "_", session_id).strip("._")[:96] or "session"
    readable = readable.encode("utf-8")[:_READABLE_BYTES].decode("utf-8", errors="ignore")
    return f"{readable}~{hashlib.sha256(session_id.encode('utf-8', errors='surrogatepass')).hexdigest()[:12]}"


def safe_session_filename_component(session_id: str) -> str:
    """Path-safe component for a (possibly untrusted ``X-Hermes-Session-Id``) ID: the ID itself while it is at most
    96 word characters and dashes, else a generated name, so distinct IDs cannot collide."""
    raw = str(session_id or "")
    return raw if re.fullmatch(r"[\w-]{1,96}", raw) else _generated_name(raw)


def session_file_stem(session_id: str) -> str:
    """*session_id* itself while it is a single path component on this host (existing file names stay as they
    are), else a generated name. On Windows ``a:b`` names a stream of a file ``a``."""
    name = f"{session_id}.json"
    plain = Path(name).name == name and not (os.name == "nt" and ":" in name) and not _GENERATED.search(session_id)
    return session_id if plain else _generated_name(session_id)
