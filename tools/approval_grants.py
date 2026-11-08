"""Scoped, context-bound, expiring approval grants — port of goose's
``ToolPermissionStore`` (``crates/goose/src/permission/permission_store.rs``).

A grant is keyed by (tool name, canonical hash of the REAL arguments), never by a
command *pattern*: it covers exactly one call shape, and it expires. The permanent
``command_allowlist`` is pattern-based and never expires; the two compose — patterns
for recurring shapes, scoped grants for one-off exact calls.

Fail-closed everywhere: an unreadable or malformed store means *no* grants (never
allow-all), and a store error at the approval gate falls through to the normal prompt.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

GRANTS_FILE = "scoped_grants.json"
SCHEMA_VERSION = 1


def grants_path(home: Optional[Path] = None) -> Path:
    """Per-profile store location: ``<HERMES_HOME>/scoped_grants.json``."""
    if home is None:
        from hermes_constants import get_hermes_home

        home = get_hermes_home()
    return Path(home) / GRANTS_FILE


def canonical_args(args: Any) -> str:
    """Stable serialization of the call arguments (sorted keys, compact)."""
    try:
        return json.dumps(args, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)
    except Exception:
        return repr(args)


def context_key(tool_name: str, args: Any) -> str:
    """Hash binding a grant to one exact (tool, args) pair — the goose ``blake3`` context hash."""
    return hashlib.sha256(f"{tool_name}\x1f{canonical_args(args)}".encode()).hexdigest()


def _load(path: Path) -> list[dict]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []  # fail-closed: unreadable/malformed store = no grants
    if not isinstance(raw, dict) or not isinstance(raw.get("grants"), list):
        return []
    return [g for g in raw["grants"] if isinstance(g, dict) and "context_key" in g and "tool" in g]


def _silent_unlink(p) -> None:
    try:
        os.unlink(p)
    except OSError:
        return


def _save(path: Path, grants: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"version": SCHEMA_VERSION, "grants": grants}, indent=2, ensure_ascii=False
    )
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".scoped_grants-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        os.replace(tmp, path)  # atomic: readers never see a half-written store
    except Exception:
        _silent_unlink(tmp)
        raise


def _purge_safely(path: Path, live: list[dict]) -> None:
    try:
        _save(path, live)
    except Exception:
        return  # best-effort; the in-memory filter in list_grants is authoritative


def grant(
    tool_name: str,
    args: Any,
    *,
    ttl_seconds: Optional[float] = None,
    label: str = "",
    home: Optional[Path] = None,
    now: Optional[float] = None,
) -> dict:
    """Record a scoped grant for exactly this (tool, args); replaces any prior grant
    for the same key. ``ttl_seconds=None`` means no expiry."""
    path = grants_path(home)
    grants = _load(path)
    key = context_key(tool_name, args)
    now = time.time() if now is None else now
    entry = {
        "tool": tool_name,
        "context_key": key,
        "label": label or canonical_args(args)[:160],
        "created_at": now,
        "expires_at": (now + ttl_seconds) if ttl_seconds else None,
    }
    grants = [g for g in grants if not (g.get("tool") == tool_name and g.get("context_key") == key)]
    grants.append(entry)
    _save(path, grants)
    return entry


def list_grants(home: Optional[Path] = None, *, now: Optional[float] = None) -> list[dict]:
    """Live grants; expired entries are purged from the store on read."""
    now = time.time() if now is None else now
    path = grants_path(home)
    grants = _load(path)
    live = [g for g in grants if g.get("expires_at") is None or g["expires_at"] > now]
    if len(live) != len(grants):
        _purge_safely(path, live)
    return live


def is_granted(tool_name: str, args: Any, *, home: Optional[Path] = None, now: Optional[float] = None) -> bool:
    """True iff a live (unexpired) grant exists for this exact (tool, args)."""
    key = context_key(tool_name, args)
    return any(g.get("tool") == tool_name and g.get("context_key") == key for g in list_grants(home, now=now))


def revoke(key: str, *, home: Optional[Path] = None) -> bool:
    """Revoke one grant by context key. Returns True if something was removed."""
    path = grants_path(home)
    grants = _load(path)
    kept = [g for g in grants if g.get("context_key") != key]
    if len(kept) == len(grants):
        return False
    _save(path, kept)
    return True


def revoke_all(*, home: Optional[Path] = None) -> int:
    path = grants_path(home)
    grants = _load(path)
    _save(path, [])
    return len(grants)
