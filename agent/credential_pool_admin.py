"""Locked credential-pool administration and target resolution."""
from __future__ import annotations

import time
from dataclasses import replace
from typing import Any, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from agent.credential_pool import CredentialPool, PooledCredential


def _cleared_status_copy(entry: PooledCredential) -> PooledCredential:
    from agent.credential_pool import _CLEAR_STATUS

    # The reset marker lets a live pool in another process tell "reset after my cooldown" from
    # "never had a status" — both read as bare None on disk (#89415).
    return replace(entry, **_CLEAR_STATUS, model_cooldowns=None, model_cooldown_kinds=None,
                   status_cleared_at=time.time(),
                   extra={k: v for k, v in entry.extra.items() if k != "failure_reason"})


class CredentialNotSavedError(RuntimeError):
    """``add_entry`` wrote the pool but the store does not hold the new row."""


class CredentialPoolAdminMixin:
    def reset_status(self, credential_id: str) -> Optional[PooledCredential]:
        """Clear only the target's local error state, preserving sibling cooldowns."""
        with self._lock:
            entry = self._find(lambda e: e.id == credential_id)
            if entry is None:
                return None
            cleared = _cleared_status_copy(entry)
            self._replace_entry(entry, cleared)
            self._persist(status_cleared_ids=[cleared.id])
            return cleared

    def set_extra(self: CredentialPool, credential_id: str, **values: Any) -> Optional[PooledCredential]:
        """Merge ``values`` into the target's ``extra`` and persist; None when no row has that id."""
        with self._lock:
            entry = self._find(lambda e: e.id == credential_id)
            if entry is None:
                return None
            updated = replace(entry, extra={**entry.extra, **values})
            self._replace_entry(entry, updated)
            self._persist()
            return updated

    def reset_statuses(self) -> int:
        """Clear exhaustion state on every entry. Returns how many were cleared.

        ``failure_reason`` lives in ``extra``, not a dataclass field, so it is
        stripped explicitly. The persist declares the cleared ids because the
        disk-recency merge reads a cleared ``last_status_at`` (None -> epoch 0)
        as a stale snapshot and would copy a still-binding cooldown back.
        """
        from agent.credential_pool import _CLEAR_STATUS

        with self._lock:
            stale = [
                e for e in self._entries
                if e.last_status or e.last_status_at or e.last_error_code or e.failure_reason or e.model_cooldowns
            ]
            if stale:
                stale_ids = {e.id for e in stale}
                self._entries = [
                    _cleared_status_copy(e) if e.id in stale_ids else e
                    for e in self._entries
                ]
                self._persist(status_cleared_ids=list(stale_ids))
            return len(stale)

    def clear_model_cooldowns(self, credential_id: str) -> Optional[PooledCredential]:
        """Drop the target's per-model rate-limit windows, keeping entitlement benches.

        ``hermes auth refresh`` rotates the grant but leaves ``model_cooldowns``
        behind, contradicting the command's own help text (#135873). A rotation
        clears the per-model 429 windows — the refreshed models' limits are live
        again — but not a Codex entitlement bench: that is a plan property of the
        account behind the token pair, so dropping it would only re-bench on the
        next turn with the same entitlement 400. Benches stay until the explicit
        ``hermes auth reset`` path (#71970). Like the reset paths, the persist
        declares the cleared id so the disk-recency merge cannot copy the
        still-binding window back over the cleared row.
        """
        from agent.credential_pool_model_cooldowns import MODEL_ENTITLEMENT_BENCH_SECONDS

        with self._lock:
            entry = self._find(lambda e: e.id == credential_id)
            if entry is None or not entry.model_cooldowns:
                return entry
            now = time.time()
            kept = {model: until for model, until in entry.model_cooldowns.items()
                    if not isinstance(until, (int, float))
                    or float(until) - now >= MODEL_ENTITLEMENT_BENCH_SECONDS / 2}
            cleared = replace(entry, model_cooldowns=(kept or None))
            self._replace_entry(entry, cleared)
            self._persist(status_cleared_ids=[cleared.id])
            return cleared

    def remove_index(self, index: int) -> Optional[PooledCredential]:
        with self._lock:
            if index < 1 or index > len(self._entries):
                return None
            removed = self._entries.pop(index - 1)
            self._entries = [replace(e, priority=p) for p, e in enumerate(self._entries)]
            self._persist(removed_ids=[removed.id], preserve_disk_order=False)
            if self._current_id == removed.id:
                self._current_id = None
            return removed

    def move_entry(self, credential_id: str, priority: int) -> Optional[PooledCredential]:
        """Place an entry at a clamped zero-based position and persist contiguous priorities."""
        from agent.credential_pool import _normalize_pool_priorities

        with self._lock:
            entry = self._find(lambda e: e.id == credential_id)
            if entry is None:
                return None
            others = [e for e in self._entries if e.id != credential_id]
            others.insert(max(0, min(int(priority), len(others))), entry)
            entries = [replace(e, priority=p) for p, e in enumerate(others)]
            # Apply load-time ordering now so the reported position survives reload.
            _normalize_pool_priorities(self.provider, entries)
            self._entries = sorted(entries, key=lambda e: e.priority)
            self._persist(preserve_disk_order=False)
            return self._find(lambda e: e.id == credential_id)

    def resolve_target(self, target: Any) -> tuple[Optional[int], Optional[PooledCredential], Optional[str]]:
        """Resolve a CLI target: exact entry id, then 1-based index for pure-digit
        strings, then a unique exact label. Returns (index, entry, error)."""
        raw = str(target or "").strip()
        if not raw:
            return None, None, "No credential target provided."

        with self._lock:
            for idx, entry in enumerate(self._entries, start=1):
                if entry.id == raw:
                    return idx, entry, None

            label_matches = [
                (idx, entry)
                for idx, entry in enumerate(self._entries, start=1)
                if str(entry.label or "").strip().lower() == raw.lower()
            ]

            # A pure-digit target is an index, never a label: otherwise a numeric
            # label silently shadows the numbered position a destructive command
            # shows in `auth list`, and duplicated numeric labels made the
            # ambiguous-label advice ("use the numeric index") unreachable.
            # isdecimal() admits only strings int() can parse; isdigit() would
            # also admit codepoints like superscript '2' which raise here.
            if raw.isdecimal():
                try:
                    index = int(raw)
                except ValueError:
                    # Beyond int()'s str-digit cap; it can never be an index,
                    # so let the label rules below decide.
                    index = None
                if index is not None:
                    if 1 <= index <= len(self._entries):
                        return index, self._entries[index - 1], None
                    if label_matches:
                        return None, None, (
                            f'No credential #{index}. A credential is labelled "{raw}"; '
                            "a digit target always means the numbered position, "
                            "so address it by entry id (see `hermes auth list`).")
                    return None, None, f"No credential #{index}."

            if len(label_matches) == 1:
                return label_matches[0][0], label_matches[0][1], None
            if len(label_matches) > 1:
                return None, None, f'Ambiguous credential label "{raw}". Use the numeric index or entry id instead.'
            return None, None, f'No credential matching "{raw}".'

    def add_entry(self, entry: PooledCredential) -> PooledCredential:
        from agent.credential_pool import (
            _borrowed_single_use_pool_root, _next_priority, _profile_owns_pool_provider,
            write_credential_pool,
        )
        from hermes_cli import auth as auth_mod
        from hermes_cli.auth_oauth_grants import uses_single_use_refresh_grants

        with self._lock:
            entry = replace(entry, priority=_next_priority(self._entries))
            self._entries.append(entry)
            borrowed_ids = self._borrowed_root_ids
            # Decided now, not from load_pool()'s snapshot: a profile with no
            # rows of its own borrows from root even when root has none, and
            # ``_persist`` would send the new row to the update-only root merge,
            # which drops it (#103694).
            profile_borrows = (
                uses_single_use_refresh_grants(self.provider)
                and not _profile_owns_pool_provider(self.provider)
                and _borrowed_single_use_pool_root() is not None
            )
            if borrowed_ids or profile_borrows:
                # ``hermes -p <profile> auth add <single-use provider>``: a fresh
                # login inside the profile is the profile's OWN credential, so
                # it goes to the profile store, never to root. Only that row is
                # written: the rest of this pool is root's (its rows, or its
                # ``providers.<id>`` login seeded through the fallback), and a
                # copy would fork that single-use refresh token (#100339). Rows
                # the profile seeds from its own sources come back on the next
                # load. Once the profile owns rows, the root fallback for this
                # provider is shadowed.
                self._entries = [entry]
                written = write_credential_pool(
                    self.provider, [entry.to_dict()],
                    token_bases=self._persisted_token_pairs,
                )
                self._persisted_token_pairs = auth_mod._token_pairs_by_id(written)
                self._borrowed_root_ids = set()
            else:
                self._persist()
            # Callers print "Added" on return; a row the store did not keep
            # must fail loudly instead.
            if not any(isinstance(row, dict) and row.get("id") == entry.id
                       for row in auth_mod.read_credential_pool(self.provider)):
                self._entries = [e for e in self._entries if e.id != entry.id]
                raise CredentialNotSavedError(
                    f"The {self.provider} credential was not saved: {auth_mod._auth_file_path()} "
                    f"does not contain it after the write, so nothing was added. Check that the file "
                    f"is writable, then run the command again."
                )
            return entry
