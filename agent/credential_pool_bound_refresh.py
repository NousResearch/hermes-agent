"""Pre-request renewal of the one credential-pool row an agent is bound to.

A pool-bound agent must keep sending its own row's token. The global Anthropic resolver answers
with env vars, the Claude Code login or the pool's first row, so asking it before every request
undid every rotation. This renews only the bound row, and only the way the pool itself would:

- a DEAD row, or one still benched (refresh cap, 429/401 cooldown), is never POSTed or handed back;
- a rotation another process wrote to the store is adopted before the request goes out, and a row
  another process removed is dropped, never renewed or written back;
- the initial Claude Code read (a Keychain subprocess on macOS) stays outside the pool lock.
  Only a due renewal needs a second read under the store and credentials locks.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from agent import anthropic_credentials
from agent.credential_persistence import fingerprint_secret_value
from agent.credential_pool import STATUS_DEAD, STATUS_EXHAUSTED, PooledCredential, _exhausted_until
from agent.credential_pool_selection import persisted_row
from agent.credential_sources import claude_code_row_off
from agent.interrupt_compat import _accepts_keyword
from hermes_cli.auth import _credential_token_pair, read_credential_pool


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


def _saved_login(pool: Any, synced: PooledCredential) -> Optional[PooledCredential]:
    """A peer can bench the new login while it is saved; a borrowed row's write keeps that only on disk."""
    saved = persisted_row(read_credential_pool(pool.provider), synced.id)
    if not saved:  # removed after the save went through
        _forget_removed_row(pool, synced)
        return None
    fingerprint = saved.get("secret_fingerprint")
    if fingerprint and fingerprint == fingerprint_secret_value(synced.access_token) \
            and _is_benched(pool, PooledCredential.from_dict(pool.provider, saved)):
        return None
    return synced


def _sync_bound_row(pool: Any, entry: PooledCredential, claude_code_creds: Optional[dict]) -> Optional[PooledCredential]:
    """Check membership before even a file rotation can persist the row again."""
    row = {}
    if entry.id in pool._persisted_token_pairs:
        row = persisted_row(read_credential_pool(pool.provider), entry.id)
        if not row:
            _forget_removed_row(pool, entry)
            return None
    stored_failure = row.get("last_status") in (STATUS_DEAD, STATUS_EXHAUSTED)
    if claude_code_creds is not None:
        # The file owns the tokens; the metadata-only pool row still owns the bench, but only for the
        # login it fingerprints. A cache-vs-file comparison can't tell which login a peer benched.
        access, fingerprint = claude_code_creds.get("accessToken"), row.get("secret_fingerprint")
        if stored_failure and access and fingerprint:
            stored = PooledCredential.from_dict(pool.provider, row)
            if fingerprint_secret_value(access) == fingerprint and _is_benched(pool, stored):
                return None
            stored_failure = False
        synced = pool._sync_anthropic_entry_from_credentials_file(entry, creds=claude_code_creds)
        if synced is None:
            return None
        # Saving a new login can observe a concurrent removal yet still return the replacement.
        if row and entry.id not in pool._persisted_token_pairs:
            _forget_removed_row(pool, entry)
            return None
        if synced is not entry:  # A new login does not inherit the previous login's bench.
            return _saved_login(pool, synced) if row else synced
    elif row:
        pair = _credential_token_pair(row)
        if pair != pool._persisted_token_pairs[entry.id] or stored_failure:
            entry = pool._sync_entry_from_pool_store(entry)
        if pair != (entry.access_token, entry.refresh_token):
            return entry  # The live pair is newer than the stored bench.
    # The same generation can have two deadlines even with identical observation times.
    # Check the store's deadline here and the live one in refresh_bound_entry.
    if stored_failure and _is_benched(pool, PooledCredential.from_dict(pool.provider, row)):
        return None
    return entry


def _forget_removed_row(pool: Any, entry: PooledCredential) -> None:
    """Drop a row another process deleted: renewing it would spend the removed account's grant,
    and the next ``_persist`` from this pool would write it back to the store."""
    pool._entries = [e for e in pool._entries if e.id != entry.id]
    pool._persisted_token_pairs.pop(entry.id, None)
    if pool._current_id == entry.id:
        pool._current_id = None


def refresh_bound_entry(pool: Any, credential_id: str, *, allow_post: bool = True,
                        codex_deadline: Optional[float] = None) -> Optional[PooledCredential]:
    """The bound row, renewed in place when near expiry; ``None`` when it is gone (here or in the
    store) or benched.

    ``None`` means "keep the key in hand": the reactive 401/429 recovery owns benched rows.
    The cursor is never moved, so the caller keeps its binding. ``codex_deadline`` is a monotonic
    deadline for a Codex renewal during a time-limited retry.
    """
    def read_login(row: PooledCredential) -> Optional[dict]:
        if pool.provider == "anthropic" and row.source == "claude_code":
            return anthropic_credentials.read_claude_code_credentials() or {}
        return None

    def available(row: PooledCredential, creds: Optional[dict]) -> Optional[PooledCredential]:
        current = _sync_bound_row(pool, row, creds)
        return None if current is None or _is_benched(pool, current) else current

    with pool._lock:
        entry = _find(pool, credential_id)
    if entry is None:
        return None
    claude_code_creds = read_login(entry)
    with pool._lock:
        entry = _find(pool, credential_id)  # re-find: a sibling may have replaced the row meanwhile
        if entry is None or claude_code_row_off(pool.provider, entry):
            return None
        entry = available(entry, claude_code_creds)
        if entry is None or not entry.refresh_token or not pool._entry_needs_refresh(entry):
            return entry
        options = {}
        if codex_deadline is not None and pool.provider == "openai-codex":
            if not _accepts_keyword(pool._refresh_entry, "codex_deadline"):
                return None  # an older pool cannot bound the renewal
            options["codex_deadline"] = codex_deadline
        # A v1.0.4 pool can outlive an in-place update and import this helper lazily. Take its
        # reentrant locks around the check and call; retrying a TypeError could spend the grant twice.
        if not _accepts_keyword(pool._refresh_entry, "recheck"):
            with pool._enter_store_locks(pool._single_use_refresh_lock_timeout()) as locks:
                if entry.source == "claude_code":
                    locks.enter_context(pool._claude_code_credentials_lock())
                current = available(entry, read_login(entry))
                if current is None or not current.refresh_token or not pool._entry_needs_refresh(current):
                    return current
                return pool._refresh_entry(current, force=False, allow_post=allow_post)
        return pool._refresh_entry(entry, force=False, allow_post=allow_post,
                                   recheck=lambda row: available(row, read_login(row)), **options)
