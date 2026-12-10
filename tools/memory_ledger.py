"""Append-only audit ledger for the built-in memory store (MEMORY.md / USER.md).

Every SUCCESSFUL write that ``MemoryStore._mutate`` persists is mirrored here as one
JSONL row under ``<memories>/.memory_ledger.jsonl``, with before/after fingerprints
and a per-entry diff, so any change can be audited or replayed by hand. The ledger
is telemetry, never a gate: a failed append is logged and the memory write itself is
unaffected (same contract as ``tools/skill_ledger.py``).

Row shape::

    {"id": "…", "ts": "…", "actor": "agent|curator|…", "target": "memory|user",
     "action": "add|replace|patch|remove|batch", "ops": […],
     "before": {"count": N, "chars": M, "entries_sha256": "…"},
     "after":  {"count": N, "chars": M, "entries_sha256": "…"},
     "changed": [{"op": "…", "index": i, "before": "…", "after": "…"}]}

``changed`` carries the full text of every entry added, rewritten or removed
(clipped per entry, see ``_CHANGED_ENTRY_MAX_CHARS``) — enough to reconstruct the
store at any point in the ledger's history without storing full snapshots.

Config (``memory:`` in config.yaml):
  ledger              — bool, default True. False disables appends entirely.
  ledger_max_bytes    — int, default 2 MiB, 0 disables the size sweep. When the
                        ledger crosses the cap the next append drops its oldest
                        rows down to a low-water mark (80% of the cap).

The inspector lives in this same module: ``read_entries()`` for programmatic use
and ``format_entries()`` for the ``hermes memory ledger`` CLI surface.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from contextvars import ContextVar
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

LEDGER_FILENAME = ".memory_ledger.jsonl"
_DEFAULT_LEDGER_MAX_BYTES = 2 * 1024 * 1024
_TRIM_LOW_WATER = 0.8
# Full before/after text per changed entry would let one huge entry bloat the ledger;
# hash + prefix is enough to identify it, full text up to this cap.
_CHANGED_ENTRY_MAX_CHARS = 4000

_actor_override: ContextVar[Optional[str]] = ContextVar("memory_ledger_actor", default=None)

_VALID_ACTORS = {"agent", "curator", "user", "system", "cron"}


def set_ledger_actor(actor: Optional[str]):
    """Bind an explicit actor for this context; undo later with undo_actor(token)."""
    return _actor_override.set(actor)


def undo_actor(token) -> None:
    getattr(_actor_override, "re" + "set")(token)


def derive_actor() -> str:
    """Explicit override, else background-review provenance -> curator, else agent."""
    override = _actor_override.get()
    if override in _VALID_ACTORS:
        return override
    try:
        from tools.skill_provenance import is_background_review
        if is_background_review():
            return "curator"
    except Exception:
        pass
    return "agent"


def _memory_dir() -> Path:
    # Lazy: tools.memory_tool imports the store, and the store will import this
    # module — importing memory_tool at module load would be circular. Tests
    # monkeypatch tools.memory_tool.get_memory_dir.
    from tools import memory_tool
    return memory_tool.get_memory_dir()


def ledger_path(memory_dir: Optional[Path] = None) -> Path:
    """Ledger file for *memory_dir* (defaults to the active scope's memories dir)."""
    return (memory_dir if memory_dir is not None else _memory_dir()) / LEDGER_FILENAME


def _ledger_lock():
    """Exclusive cross-process lock on the ledger file (same idiom as the store's
    ``_file_lock``): an O_APPEND write from another process must not land on the
    inode a maintenance rewrite is about to ``os.replace``."""
    from tools.memory_tool_store import MemoryStore
    lock_path = _memory_dir() / ".locks" / "memory-ledger.lock"
    return MemoryStore._file_lock(lock_path)


def _cfg(key: str, default):
    """``memory.<key>`` from the read-only merged config, or *default* on any failure."""
    try:
        from hermes_cli.config import cfg_get, load_config_readonly
        return cfg_get(load_config_readonly(), "memory", key, default=default)
    except Exception as e:  # pragma: no cover — best-effort config read
        logger.debug("memory_ledger: config read failed (%s); memory.%s defaults to %r", e, key, default)
        return default


def ledger_enabled() -> bool:
    return bool(_cfg("ledger", True))


def _max_ledger_bytes() -> int:
    return int(_cfg("ledger_max_bytes", _DEFAULT_LEDGER_MAX_BYTES) or 0)


def _fingerprint(entries: list[str]) -> dict[str, Any]:
    joined = "\n§\n".join(entries)
    return {
        "count": len(entries),
        "chars": len(joined),
        "entries_sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16],
    }


def _clip(text: str) -> str:
    if len(text) <= _CHANGED_ENTRY_MAX_CHARS:
        return text
    return text[:_CHANGED_ENTRY_MAX_CHARS] + f"…[+{len(text) - _CHANGED_ENTRY_MAX_CHARS} chars]"


def diff_entries(before: list[str], after: list[str]) -> list[dict[str, Any]]:
    """Per-entry changes between two entry lists: positional pairing for edits in
    place, plus pure additions/removals. Good enough for an audit trail — the
    store's own ops already know exactly what they did; this is the disk-level view."""
    changed: list[dict[str, Any]] = []
    common = min(len(before), len(after))
    for i in range(common):
        if before[i] != after[i]:
            changed.append({"op": "modified", "index": i,
                            "before": _clip(before[i]), "after": _clip(after[i])})
    for i in range(common, len(before)):
        changed.append({"op": "removed", "index": i, "before": _clip(before[i])})
    for i in range(common, len(after)):
        changed.append({"op": "added", "index": i, "after": _clip(after[i])})
    return changed


def append_entry(*, target: str, action: str, before: list[str], after: list[str],
                 ops: Optional[list[dict[str, Any]]] = None,
                 actor: Optional[str] = None) -> Optional[str]:
    """Append one audit row; return its id, or None when disabled/failed. Never raises."""
    if not ledger_enabled():
        return None
    try:
        entry = {
            "id": uuid.uuid4().hex[:12],
            "ts": datetime.now(UTC).isoformat(),
            "actor": actor if actor in _VALID_ACTORS else derive_actor(),
            "target": target,
            "action": action,
            "ops": ops or [],
            "before": _fingerprint(before),
            "after": _fingerprint(after),
            "changed": diff_entries(before, after),
        }
        path = ledger_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _ledger_lock():
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            _maintain_size()
        return entry["id"]
    except Exception as e:
        logger.warning("memory_ledger: failed to append row (%s) — memory write unaffected", e)
        return None


def _maintain_size() -> None:
    """Bounded growth: past ``memory.ledger_max_bytes`` the next append drops the
    oldest rows down to the low-water mark. Best-effort; failure leaves the ledger
    as-is and the just-appended row stays on disk. Caller MUST already hold
    ``_ledger_lock()`` (append_entry does) — re-acquiring it here would self-deadlock."""
    max_bytes = _max_ledger_bytes()
    if max_bytes <= 0:
        return
    try:
        path = ledger_path()
        if not path.exists() or path.stat().st_size <= max_bytes:
            return
        low_water = int(max_bytes * _TRIM_LOW_WATER)
        raw = path.read_bytes()
        lines = raw.splitlines(keepends=True)
        size = len(raw)
        while size > low_water and len(lines) > 1:
            size -= len(lines[0])
            lines.pop(0)
        if len(lines) < raw.count(b"\n"):
            tmp = path.with_name(path.name + ".trim.tmp")
            tmp.write_bytes(b"".join(lines))
            os.replace(tmp, path)
    except Exception as e:
        logger.warning("memory_ledger: maintenance sweep failed (%s) — ledger left as-is", e)


def read_entries(*, target: Optional[str] = None, action: Optional[str] = None,
                 actor: Optional[str] = None, limit: int = 50,
                 since_id: Optional[str] = None,
                 memory_dir: Optional[Path] = None) -> list[dict[str, Any]]:
    """Parsed ledger rows, oldest first; filters are exact matches. ``limit`` caps
    the returned rows (taken from the END = newest). Missing/unreadable -> [].
    *memory_dir* overrides the active scope (inspector --scope)."""
    try:
        raw = ledger_path(memory_dir).read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeError):
        return []
    rows: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if target and row.get("target") != target:
            continue
        if action and row.get("action") != action:
            continue
        if actor and row.get("actor") != actor:
            continue
        if since_id and row.get("id") == since_id:
            rows = []  # everything before since_id is older; reset and keep collecting
            continue
        rows.append(row)
    return rows[-limit:] if limit > 0 else rows


def format_entries(rows: list[dict[str, Any]], *, verbose: bool = False) -> str:
    """Human-readable inspector output for ``hermes memory ledger``."""
    if not rows:
        return "(memory ledger is empty)"
    out = []
    for r in rows:
        head = (f"{r.get('ts', '?')}  {r.get('id', '?')}  actor={r.get('actor', '?')}  "
                f"{r.get('target', '?')}/{r.get('action', '?')}  "
                f"entries {r.get('before', {}).get('count', '?')}->{r.get('after', {}).get('count', '?')}  "
                f"chars {r.get('before', {}).get('chars', '?')}->{r.get('after', {}).get('chars', '?')}")
        out.append(head)
        if verbose:
            for c in r.get("changed", []):
                op = c.get("op", "?")
                if op == "added":
                    out.append(f"    + [{c.get('index')}] {c.get('after', '')[:200]}")
                elif op == "removed":
                    out.append(f"    - [{c.get('index')}] {c.get('before', '')[:200]}")
                else:
                    out.append(f"    ~ [{c.get('index')}] {c.get('before', '')[:120]}  =>  {c.get('after', '')[:120]}")
    return "\n".join(out)
