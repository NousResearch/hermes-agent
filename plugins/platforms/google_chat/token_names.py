"""File names of the per-user OAuth tokens, and the names used before they carried a digest."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from hermes_constants import get_hermes_home

# Filesystem-safe key: lowercase, keep ``[a-z0-9._-@]`` so token files stay
# human-readable under ``ls ~/.hermes/google_chat_user_tokens/``.
_EMAIL_FS_RE = re.compile(r"[^a-z0-9._@-]+")
_RESOURCE_NAME_RE = re.compile(r"users/[a-z0-9_-]+")


def ambiguous_name(key: str) -> Optional[str]:
    """The cleaned name of a normalized key when other keys clean to it too, else ``None``.

    A replaced character makes the name ambiguous (``o'brien@`` and ``o_brien@`` both give
    ``o_brien@``). ``users/<id>`` (what ``/setup-files`` stores under) has one reading."""
    cleaned = _EMAIL_FS_RE.sub("_", key)
    return None if cleaned == key or _RESOURCE_NAME_RE.fullmatch(key) else cleaned


def older_token_file(email: Optional[str]) -> Optional[Path]:
    """The token file ``email`` had before its name carried a digest, if it is still there.

    It may as well be a similar address's token, so callers never load, revoke or delete it."""
    name = ambiguous_name((email or "").strip().lower())
    path = get_hermes_home() / "google_chat_user_tokens" / f"{name}.json"
    return path if name and path.exists() else None
