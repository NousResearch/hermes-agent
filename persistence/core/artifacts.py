"""Per-session on-disk artifacts removed alongside a deleted session row.

The transcript files of the sessions a destructive verb removes are unlinked after the deleting transaction commits. ``RoutingRepository.prune_never_active`` takes them as an explicit ``artifacts`` argument carrying the directory and the layout, never as a filesystem location the backend resolves on its own: profile scope (root AGENTS.md, never hardcode the home) is the caller's to bind. The other destructive verbs take no artifacts argument; they return the removed ids, and the caller removes the files after the commit (``session_retention.after_sessions_removed``).

Layout includes ``<id>.json`` and ``<id>.jsonl`` (the transcript pair), ``session_<id>.json`` (the snapshot), and every ``request_dump_<id>_*.json`` (gateway request dumps), with the id matched literally. Removal is best-effort by design: a missing file is nothing, an ``OSError`` is swallowed, and the store transition has already committed, so a filesystem hiccup never fails or rolls back a delete. Removal covers exactly the ids the transition removed (a cascaded delegate child's files go with it; a refused or unknown target's files stay).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

from .identity import SessionId

__all__ = ["REQUEST_DUMP_PATTERN", "TRANSCRIPT_SUFFIXES", "SessionArtifacts"]

TRANSCRIPT_SUFFIXES: tuple[str, ...] = (".json", ".jsonl")
REQUEST_DUMP_PATTERN = "request_dump_{session_id}_*.json"


_DUMP_PREFIX, _DUMP_SUFFIX = REQUEST_DUMP_PATTERN.split("{session_id}_*")


# What the writer puts after the id: a ``YYYYMMDD_HHMMSS_ffffff`` stamp (one part in older dumps).
_DUMP_BODY = re.compile(r"(.+?)_(?:\d{8}_\d{6}_\d{6}|[^_]*)", re.DOTALL)


def _is_dump_of(name: str, ids: frozenset[str]) -> bool:
    """True when *name* is a request dump whose WHOLE id is in *ids*: deleting ``foo`` keeps ``foo_bar``'s dumps."""
    if not (name.startswith(_DUMP_PREFIX) and name.endswith(_DUMP_SUFFIX)):
        return False
    body = _DUMP_BODY.fullmatch(name[len(_DUMP_PREFIX):-len(_DUMP_SUFFIX)])
    return body is not None and body[1] in ids


@dataclass(frozen=True, slots=True)
class SessionArtifacts:
    """Where a scope's per-session files live; passed by the caller to ``RoutingRepository.prune_never_active``."""

    transcript_dir: Path

    def _fixed_paths(self, sid: str) -> list[Path]:
        """The id's own files. An id can come from an imported export, so a name that would leave the directory
        (``../x``, an absolute path) or is the gateway's ``sessions.json`` routing file is not one of them."""
        names = [f"{sid}{suffix}" for suffix in TRANSCRIPT_SUFFIXES] + [f"session_{sid}.json"]
        paths = [(name, self.transcript_dir / name) for name in names if name.casefold() != "sessions.json"]
        return [path for name, path in paths if path.name == name and path.parent == self.transcript_dir]

    def _request_dumps(self, ids: frozenset[str]) -> list[Path]:
        """Existing request dumps of any id in *ids*, from ONE directory listing: a bulk prune of
        a thousand sessions used to rescan the transcript directory once per session."""
        try:
            names = os.listdir(self.transcript_dir)
        except OSError:
            return []
        return sorted(self.transcript_dir / name for name in names if _is_dump_of(name, ids))

    def paths_for(self, session_id: SessionId) -> tuple[Path, ...]:
        """Existing request dumps plus the id's transcript and snapshot paths whether or not they exist."""
        sid = str(session_id)
        return tuple(self._fixed_paths(sid) + self._request_dumps(frozenset((sid,))))

    def remove_for(self, session_ids: Iterable[SessionId]) -> None:
        """Unlink every artifact of every id, best-effort: missing files and ``OSError`` are ignored."""
        ids = frozenset(str(sid) for sid in session_ids)
        if not ids:
            return
        for path in [p for sid in sorted(ids) for p in self._fixed_paths(sid)] + self._request_dumps(ids):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
