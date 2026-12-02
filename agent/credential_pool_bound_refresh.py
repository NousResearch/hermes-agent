"""Pre-request renewal of the one credential-pool row an agent is bound to.

A pool-bound agent must keep sending its own row's token. The global Anthropic resolver answers
with env vars, the Claude Code login or the pool's first row, so asking it before every request
undid every rotation. This renews only the bound row, and only the way the pool itself would:

- a DEAD row, or one still benched (refresh cap, 429/401 cooldown), is never POSTed or handed back;
- a rotation another process wrote to the store is adopted before the request goes out, and a row
  another process removed is dropped, never renewed or written back;
- the Claude Code credentials (a Keychain subprocess on macOS) are read outside the pool lock,
  so sibling agents sharing one pool never queue behind each other's read.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from agent.credential_pool import STATUS_DEAD, STATUS_EXHAUSTED, PooledCredential, _exhausted_until


def _is_benched(pool: Any, entry: PooledCredential) -> bool:
    """Same availability rule as ``CredentialPool._available_entries`` (model cooldowns aside)."""
    if entry.last_status == STATUS_DEAD:
        return True
    if entry.last_status != STATUS_EXHAUSTED:
        return False
    until = _exhausted_until(entry, sole_credential=pool._is_sole_credential())
    return until is not None and time.time() < until


def _find(pool: Any, credential_id: str) -> Optional[PooledCredential]:
    return pool._find(lambda e: e.id == credential_id)


def _store_state(pool: Any, entry: PooledCredential) -> str:
    """``"moved"`` when another process wrote a different token pair (or status) for this row since
    this pool last read or wrote it, ``"removed"`` when the row this pool read is gone from the store
    (``hermes auth remove``), else ``"same"``. A pair this process holds newer is never rolled back."""
    if entry.id not in pool._persisted_token_pairs:  # an in-memory pool that never read this row
        return "same"
    from hermes_cli.auth import _credential_token_pair, read_credential_pool
    if entry.id in getattr(pool, "_borrowed_root_ids", ()):
        from hermes_cli.auth_oauth_grants import identify_borrowed_pool_rows, read_credential_pool_slice

        rows, borrowed = read_credential_pool_slice(pool.provider)
        if not borrowed:
            return "removed"  # a new profile pool shadows the cached root selection
        rows = identify_borrowed_pool_rows(pool.provider, rows)
    else:
        rows = read_credential_pool(pool.provider)
    row = next((r for r in rows if isinstance(r, dict) and r.get("id") == entry.id), None)
    if row is None:
        return "removed"
    moved = (_credential_token_pair(row) != pool._persisted_token_pairs.get(entry.id)
             or row.get("last_status") in (STATUS_DEAD, STATUS_EXHAUSTED))
    return "moved" if moved else "same"


def _forget_removed_row(pool: Any, entry: PooledCredential) -> None:
    """Drop a row another process deleted: renewing it would spend the removed account's grant,
    and the next ``_persist`` from this pool would write it back to the store."""
    pool._entries = [e for e in pool._entries if e.id != entry.id]
    pool._persisted_token_pairs.pop(entry.id, None)
    if pool._current_id == entry.id:
        pool._current_id = None


def refresh_bound_entry(pool: Any, credential_id: str, *, allow_post: bool = True) -> Optional[PooledCredential]:
    """The bound row, renewed in place when near expiry; ``None`` when it is gone (here or in the
    store) or benched.

    ``None`` means "keep the key in hand": the reactive 401/429 recovery owns benched rows.
    The cursor is never moved, so the caller keeps its binding.
    """
    with pool._lock:
        entry = _find(pool, credential_id)
    if entry is None:
        return None
    claude_code_creds = None
    if pool.provider == "anthropic" and entry.source == "claude_code":
        from agent.anthropic_credentials import read_claude_code_credentials
        claude_code_creds = read_claude_code_credentials() or {}
    with pool._lock:
        entry = _find(pool, credential_id)  # re-find: a sibling may have replaced the row meanwhile
        if entry is None:
            return None
        if claude_code_creds is not None:
            entry = pool._sync_anthropic_entry_from_credentials_file(entry, creds=claude_code_creds)
        else:
            state = _store_state(pool, entry)
            if state == "removed":
                _forget_removed_row(pool, entry)
                return None
            if state == "moved":
                entry = pool._sync_entry_from_pool_store(entry)
        if _is_benched(pool, entry):
            return None
        if not entry.refresh_token or not pool._entry_needs_refresh(entry):
            return entry
        return pool._refresh_entry(entry, force=False, allow_post=allow_post)
