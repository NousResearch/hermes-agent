"""Single-use OAuth grant hygiene: strip cloned grants from profiles, heal forked grants.

Split out of ``hermes_cli/auth.py`` and re-exported there; origin helpers are imported lazily
inside each function so ``hermes_cli.auth.<name>`` patches still intercept (and no import cycle).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, overload
from hermes_cli.auth_constants import _decode_jwt_claims
from utils import file_signature

# Log-record parity with the origin module (caplog tests pin "hermes_cli.auth").
logger = logging.getLogger("hermes_cli.auth")

# Pool providers whose OAuth refresh tokens are SINGLE-USE: redeeming rotates the pair and
# revokes the old one, so a grant forked into two auth.json files is ONE credential with two
# owners — the first to refresh strands the other with ``invalid_grant`` /
# ``refresh_token_reused``.
# Profiles must never receive a copy: ONE grant lives at the global root and named profiles read
# it through the ``read_credential_pool`` root fallback.
SINGLE_USE_REFRESH_POOL_PROVIDERS = frozenset({"anthropic", "openai-codex", "xai-oauth", "nous"})


def uses_single_use_refresh_grants(provider: str) -> bool:
    """A built-in single-use-refresh provider, or a plugin profile declaring ``single_use_refresh_token``."""
    if provider in SINGLE_USE_REFRESH_POOL_PROVIDERS:
        return True
    try:
        from providers import get_provider_profile

        return bool(getattr(get_provider_profile(provider), "single_use_refresh_token", False))
    except Exception:
        logger.debug("Could not read provider profile for %s", provider, exc_info=True)
        return False

# Singleton credential files holding the same single-use grants outside ``auth.json``. Copying one
# into a profile re-seeds a forked pool row on the profile's next ``load_pool()``.
SINGLE_USE_OAUTH_SINGLETON_FILES = (".anthropic_oauth.json",)

# Providers whose device-code grants live under ``providers.<id>`` (not only the pool).
# Only a block carrying a refresh token is a forkable grant: an agent_key-only ``nous`` block is
# not single-use and must survive.
_DEVICE_CODE_BLOCK_PROVIDERS = ("openai-codex", "xai-oauth", "nous")


def _block_tokens(block: dict[str, Any]) -> dict[str, Any]:
    # Codex/xAI nest the pair under ``tokens``; Nous stores it flat on the block.
    tokens = block.get("tokens")
    return tokens if isinstance(tokens, dict) else block


def _is_forkable_pool_row(provider_id: str, entry: Any) -> bool:
    # An agent_key-only nous row carries no single-use refresh token: it is not a fork, and
    # stripping it while its providers block survives lets the profile's next load_pool('nous')
    # write that block over root's shared row. Same refresh_token gate the block strip uses.
    if not _is_oauth_pool_payload(entry):
        return False
    # Pool rows are flat (no ``tokens`` nesting), so read refresh_token directly.
    return provider_id != "nous" or bool(str(entry.get("refresh_token") or "").strip())


def _is_oauth_pool_payload(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    # Legacy rows predating ``auth_type``: an Anthropic OAuth access token or any row carrying a
    # refresh token is an OAuth grant.
    return (
        str(entry.get("auth_type") or "").strip().lower() == "oauth"
        or bool(str(entry.get("refresh_token") or "").strip())
        or str(entry.get("access_token") or "").startswith("sk-ant-oat"))


def merge_snapshot_auth_preserving_live_single_use_grants(
    snapshot_store: dict[str, Any], live_store: dict[str, Any],
) -> dict[str, Any]:
    """Restore historical auth state without reviving spent single-use OAuth generations.

    Snapshot metadata may be restored onto a live grant only when its stable row id proves the
    lineage. Historical single-use refresh material with no live counterpart is dropped because
    there is no local evidence that it is still redeemable. Current live grants always survive.
    """
    from hermes_cli.auth import _credential_token_pair, _merge_pool_row_generation

    restored = copy.deepcopy(snapshot_store)
    snapshot_pool = restored.get("credential_pool")
    live_pool = live_store.get("credential_pool")

    pooled = {*(live_pool if isinstance(live_pool, dict) else ()),
              *(snapshot_pool if isinstance(snapshot_pool, dict) else ())}
    plugin_ids = {p for p in pooled if p not in SINGLE_USE_REFRESH_POOL_PROVIDERS and uses_single_use_refresh_grants(p)}
    for provider_id in (*SINGLE_USE_REFRESH_POOL_PROVIDERS, *sorted(plugin_ids)):
        live_rows = live_pool.get(provider_id) if isinstance(live_pool, dict) else None
        if not isinstance(live_rows, list):
            live_rows = []
        snapshot_rows = (
            snapshot_pool.get(provider_id) if isinstance(snapshot_pool, dict) else None
        )
        if not isinstance(snapshot_rows, list):
            snapshot_rows = []

        live_grants = [
            row for row in live_rows if _is_forkable_pool_row(provider_id, row)
        ]
        snapshot_has_grants = any(
            _is_forkable_pool_row(provider_id, row) for row in snapshot_rows
        )
        if not live_grants and not snapshot_has_grants:
            continue

        if not isinstance(snapshot_pool, dict):
            snapshot_pool = restored["credential_pool"] = {}

        live_rows_by_id = {
            row.get("id"): row
            for row in live_rows
            if isinstance(row, dict)
            and isinstance(row.get("id"), str)
            and row.get("id")
        }
        live_grants_by_id = {
            row_id: row
            for row_id, row in live_rows_by_id.items()
            if _is_forkable_pool_row(provider_id, row)
        }
        live_without_id = [
            copy.deepcopy(row)
            for row in live_grants
            if not (isinstance(row.get("id"), str) and row.get("id"))
        ]
        merged_snapshot: list[dict[str, Any]] = []
        consumed_ids: set[str] = set()

        for snapshot_row in snapshot_rows:
            row_id = snapshot_row.get("id") if isinstance(snapshot_row, dict) else None
            live_row = (
                live_rows_by_id.get(row_id)
                if isinstance(row_id, str) and row_id
                else None
            )
            live_is_grant = _is_forkable_pool_row(provider_id, live_row)
            snapshot_is_grant = _is_forkable_pool_row(provider_id, snapshot_row)

            if snapshot_is_grant:
                # A snapshot-only generation may already have spent its refresh token upstream.
                # Stable id + a current row is the only local proof of which credential identity
                # replaced it. Current non-OAuth state wins as a unit; current OAuth state keeps
                # the snapshot metadata while substituting its authoritative token generation.
                if live_row is None or row_id in consumed_ids:
                    continue
                consumed_ids.add(row_id)
                if live_is_grant:
                    merged_snapshot.append(
                        _merge_pool_row_generation(
                            snapshot_row,
                            live_row,
                            provider_id,
                            base_pair=_credential_token_pair(snapshot_row),
                        )
                    )
                else:
                    merged_snapshot.append(copy.deepcopy(live_row))
                continue

            if live_is_grant:
                if row_id in consumed_ids:
                    continue
                consumed_ids.add(row_id)
                # The historical row changed auth shape but still claims a live OAuth row's stable
                # identity. Keep the live row as a unit rather than manufacturing two credentials.
                merged_snapshot.append(copy.deepcopy(live_row))
            else:
                # Ordinary credentials are historical state: restore the snapshot's version.
                merged_snapshot.append(snapshot_row)

        live_only = [
            copy.deepcopy(row)
            for row_id, row in live_grants_by_id.items()
            if row_id not in consumed_ids
        ]
        snapshot_pool[provider_id] = live_without_id + live_only + merged_snapshot

    snapshot_providers = restored.get("providers")
    live_providers = live_store.get("providers")
    for provider_id in _DEVICE_CODE_BLOCK_PROVIDERS:
        snapshot_block = (
            snapshot_providers.get(provider_id)
            if isinstance(snapshot_providers, dict)
            else None
        )
        live_block = (
            live_providers.get(provider_id)
            if isinstance(live_providers, dict)
            else None
        )
        snapshot_has_refresh = (
            isinstance(snapshot_block, dict)
            and bool(_block_tokens(snapshot_block).get("refresh_token"))
        )
        live_has_refresh = (
            isinstance(live_block, dict)
            and bool(_block_tokens(live_block).get("refresh_token"))
        )
        if not snapshot_has_refresh and not live_has_refresh:
            continue

        if not isinstance(snapshot_providers, dict):
            snapshot_providers = restored["providers"] = {}
        if isinstance(live_block, dict):
            snapshot_providers[provider_id] = copy.deepcopy(live_block)
        else:
            # No current generation exists. Restoring the historical refresh token would
            # resurrect a credential whose single-use token may already be spent.
            snapshot_providers.pop(provider_id, None)

    return restored

def _is_pkce_row(row: dict[str, Any]) -> bool:
    return str(row.get("source") or "").endswith("hermes_pkce")


def _declared_single_use(provider_id: str) -> Optional[bool]:
    """The bound home's ``single_use_refresh_token`` declaration for *provider_id*.

    ``None`` when no profile declares the provider and no plugin failed to load: a built-in pool
    with no provider profile. A failed plugin import may have owned the provider, so a miss then
    fails closed (``True``).
    """
    from providers import get_provider_profile, plugin_load_errors

    profile = get_provider_profile(provider_id)
    if profile is not None:
        return bool(getattr(profile, "single_use_refresh_token", False))
    return True if plugin_load_errors() else None


def _single_use_in_source(provider_id: str, source_profile_dir: Optional[Path]) -> bool:
    """Whether a cloned *provider_id* grant is single-use, read in the active OR clone-source home.

    A plugin installed only in the source profile is invisible to the active home's registry, so
    its declaration is read with the source home bound as a profile scope: provider plugins load into
    a per-home layer, so the active home's registry never gains the source's plugins. A lookup that
    raises, or misses while a plugin failed to load, fails closed (strip): a dropped grant means a
    fresh sign-in, a forked one is revoked.
    """
    if provider_id in SINGLE_USE_REFRESH_POOL_PROVIDERS:
        return True
    try:
        declared = _declared_single_use(provider_id)
        if declared is None and source_profile_dir is not None:
            from agent.runtime_scope import bind_profile_scope

            with bind_profile_scope(source_profile_dir, hydrate_secrets=False):
                declared = _declared_single_use(provider_id)
    except Exception:
        logger.debug("Could not read the single-use declaration of %s", provider_id, exc_info=True)
        return True
    return bool(declared)


def strip_cloned_single_use_oauth_grants(profile_dir: Path,
                                         source_profile_dir: Optional[Path] = None) -> dict[str, Any]:
    """Remove forked single-use OAuth grants from a freshly cloned profile.

    ``source_profile_dir`` is the home the credentials were copied from; plugins installed only
    there still decide which providers use single-use refresh tokens.

    Called after any path that copies credential files between profiles (``hermes profile create
    --clone-all``, the dashboard/TUI ``mirror_credentials`` flow). API-key pool rows are kept — a
    static key is safe to duplicate. Returns ``{"pool": [...provider ids], "providers": [...],
    "files": [...]}`` of what was stripped. Never raises: a clone must not fail because hygiene
    could not run — the caller logs the summary.
    """
    from hermes_cli.auth import _same_path, _save_auth_store
    stripped: dict[str, Any] = {"pool": [], "providers": [], "files": []}
    profile_dir = Path(profile_dir)
    for name in SINGLE_USE_OAUTH_SINGLETON_FILES:
        target = profile_dir / name
        try:
            if target.is_file() or target.is_symlink():
                target.unlink()
                stripped["files"].append(name)
        except OSError:
            logger.debug("Could not remove cloned %s from %s", name, profile_dir, exc_info=True)
    auth_path = profile_dir / "auth.json"
    if not auth_path.is_file():
        return stripped
    # A profile auth.json that IS the shared root store (symlink / hardlink) is not a clone;
    # stripping it would delete every profile's single-use grants. _is_same_auth_store swallows
    # a samefile() OSError as "two stores", which here would fail OPEN — so resolve identity
    # positively: same path, or samefile() says so; any error refuses.
    try:
        from hermes_constants import get_default_hermes_root
        root_auth_path = get_default_hermes_root() / "auth.json"
        if _same_path(auth_path, root_auth_path) or (
            root_auth_path.exists() and auth_path.samefile(root_auth_path)
        ):
            return stripped
    except Exception:
        return stripped
    try:
        store = json.loads(auth_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        store = None
    if not isinstance(store, dict):
        return stripped
    changed = False
    pool = store.get("credential_pool")
    if isinstance(pool, dict):
        for provider_id in list(pool):
            entries = pool.get(provider_id)
            if not isinstance(entries, list) or not _single_use_in_source(provider_id, source_profile_dir):
                continue
            kept = [e for e in entries if not _is_forkable_pool_row(provider_id, e)]
            if len(kept) != len(entries):
                changed = True
                stripped["pool"].append(provider_id)
                if kept:
                    pool[provider_id] = kept
                else:
                    # No local rows → read_credential_pool falls back to the root slice.
                    del pool[provider_id]
    providers = store.get("providers")
    if isinstance(providers, dict):
        # _load_provider_state has the same root fallback, so dropping the copy keeps the
        # profile working while removing the fork.
        for provider_id in _DEVICE_CODE_BLOCK_PROVIDERS:
            block = providers.get(provider_id)
            if isinstance(block, dict) and _block_tokens(block).get("refresh_token"):
                del providers[provider_id]
                stripped["providers"].append(provider_id)
                changed = True
    if not changed:
        return stripped
    try:
        _save_auth_store(store, target_path=auth_path)
    except Exception:
        logger.debug(
            "Failed to strip cloned single-use OAuth grants from %s", auth_path, exc_info=True)
    return stripped


_OAUTH_TOKEN_FIELDS = (
    "access_token", "refresh_token", "expires_at", "expires_at_ms", "last_refresh")

_oauth_heal_notices: list[str] = []

# provider -> fingerprint (see ``_heal_forked_single_use_oauth_grants``) of the last store
# verified fork-free; lets load_pool() skip the locked scan.
_oauth_heal_clean_marks: dict[str, tuple[Any, ...]] = {}

# Filename for the ON-DISK twin of ``_oauth_heal_clean_marks``. The in-memory mark only silences
# the heal for the life of ONE process, so every fresh `hermes` invocation and every new worker
# re-pays the heal's two nested EXCLUSIVE auth-store locks just to discover there is nothing to
# consolidate. Behind a sibling holding those locks that costs a full AUTH_LOCK_TIMEOUT_SECONDS
# per provider (measured: 30s for two providers on an otherwise-idle machine) before the process
# can do anything at all.
_OAUTH_HEAL_CLEAN_MARK_FILENAME = "oauth_heal_clean.json"


def _json_shape(fingerprint: tuple) -> list:
    """The fingerprint as it reads back from JSON (tuples become lists), so the on-disk compare
    is exact."""
    return json.loads(json.dumps(fingerprint))


def _oauth_heal_clean_mark_path() -> Optional[Path]:
    """Where the persisted clean marks live, or None when unavailable."""
    try:
        from hermes_cli.auth import _auth_file_path

        return _auth_file_path().parent / "cache" / _OAUTH_HEAL_CLEAN_MARK_FILENAME
    except Exception:
        return None


def _persisted_oauth_heal_fingerprint(provider_id: str) -> Optional[list]:
    """The stored clean-mark fingerprint for ``provider_id``, or None.

    Pure cache read: any problem at all (absent, unreadable, corrupt, wrong shape) means "no
    mark", which falls through to the locked heal — the pre-existing behaviour. It must never
    raise into a credential path.
    """
    path = _oauth_heal_clean_mark_path()
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    stored = data.get(provider_id)
    return stored if isinstance(stored, list) else None


def _persist_oauth_heal_clean_mark(provider_id: str, fingerprint: tuple) -> None:
    """Record ``provider_id`` as clean for this exact fingerprint.

    Best-effort by design: a failed write only means the next process re-runs the heal, which is
    what it did before this cache existed.
    """
    path = _oauth_heal_clean_mark_path()
    if path is None:
        return
    try:
        from utils import atomic_json_write

        try:
            existing = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            existing = {}
        if not isinstance(existing, dict):
            existing = {}
        marks = {
            key: value for key, value in existing.items()
            if isinstance(key, str) and isinstance(value, list)
        }
        new_mark = _json_shape(fingerprint)
        if marks.get(provider_id) == new_mark:
            return  # already recorded; skip the rewrite
        marks[provider_id] = new_mark
        from hermes_constants import mkdir_under_hermes_home
        mkdir_under_hermes_home(path.parent)
        # 0o600 like the MCP schema cache: this names credential-store paths.
        atomic_json_write(path, marks, mode=0o600)
    except Exception:
        logger.debug(
            "%s: could not persist the forked-OAuth clean mark", provider_id, exc_info=True)


def _mark_oauth_heal_clean(provider_id: str, fingerprint: tuple) -> None:
    """Stamp the clean mark both in memory and on disk."""
    _oauth_heal_clean_marks[provider_id] = fingerprint
    _persist_oauth_heal_clean_mark(provider_id, fingerprint)


def consume_oauth_heal_notices() -> list[str]:
    """Return (and clear) human-readable notes about heals run in this process.

    ``hermes auth list`` / ``hermes auth status`` print them so the user sees the consolidation.
    """
    from hermes_cli.auth import _oauth_heal_notices
    notes = list(_oauth_heal_notices)
    _oauth_heal_notices.clear()
    return notes


def _oauth_stamps(
        entry: dict[str, Any]) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """(JWT iat, local issue stamp, expires) epoch seconds of an OAuth pair."""
    from agent.credential_pool_timestamps import _parse_absolute_timestamp
    claims = _decode_jwt_claims(entry.get("access_token"))

    def first(*values: Any) -> Optional[float]:
        return next((ts for ts in map(_parse_absolute_timestamp, values) if ts), None)
    return (first(claims.get("iat")), first(entry.get("last_refresh"), entry.get("obtained_at")),
            first(claims.get("exp"), entry.get("expires_at_ms"), entry.get("expires_at")))


def _sign(x: Optional[float], y: Optional[float]) -> Optional[int]:
    """Order of two stamps when both are known, else None."""
    return None if x is None or y is None else (x > y) - (x < y)


def oauth_pair_order(a: dict[str, Any], b: dict[str, Any]) -> Optional[int]:
    """1 when *a* holds the later-issued OAuth pair than *b*, -1 the earlier, 0 tied, None unstamped.

    ISSUE time decides: a rotation always issues later, but not always later-expiring (the Portal
    sets access TTLs per client and per issue), so expiry only orders pairs lacking an issue stamp
    on either side. Equal whole-second ``iat`` claims (two rotations in one second) fall to the
    sub-second local issue stamp, and stay a tie without one. A side with no stamp at all is older.
    """
    (ia, la, ea), (ib, lb, eb) = _oauth_stamps(a), _oauth_stamps(b)
    if ia is not None and ib is not None:
        return _sign(ia, ib) or _sign(la, lb) or 0
    issued = _sign(ia or la, ib or lb)
    if issued is not None:
        return issued
    if _sign(ea, eb):
        return _sign(ea, eb)
    sa, sb = (ia, la, ea), (ib, lb, eb)
    a_any, b_any = any(v is not None for v in sa), any(v is not None for v in sb)
    if not a_any and not b_any:
        return None
    return 0 if a_any == b_any else (1 if a_any else -1)


def _oauth_fresher(candidate: dict[str, Any], target: dict[str, Any]) -> bool:
    return oauth_pair_order(candidate, target) == 1


def _find_root_counterpart(
    profile_row: dict[str, Any], root_rows: list[dict[str, Any]]) -> Optional[int]:
    """Index of the root OAuth row that shares a grant lineage with *profile_row*.

    Only a copied row ID or shared token material establishes lineage. The same
    account/client can issue multiple independent grants; identity is not proof.
    """
    from hermes_cli.auth import _nonempty_str
    candidates = [i for i, r in enumerate(root_rows) if _is_oauth_pool_payload(r)]
    if not candidates:
        return None
    pid = profile_row.get("id")
    for i in candidates:
        if pid and root_rows[i].get("id") == pid:
            return i
    for key in ("refresh_token", "access_token"):
        p_val = profile_row.get(key)
        if not _nonempty_str(p_val):
            continue
        for i in candidates:
            if root_rows[i].get(key) == p_val:
                return i
    return None


def _adopt_oauth_material(target: dict[str, Any], winner: dict[str, Any]) -> dict[str, Any]:
    """Return *target* carrying *winner*'s token pair, status markers cleared."""
    from hermes_cli.auth import _POOL_STATUS_FIELDS
    merged = dict(target)
    for key in _OAUTH_TOKEN_FIELDS:
        if winner.get(key) is not None:
            merged[key] = winner[key]
        else:
            merged.pop(key, None)
    merged.update(dict.fromkeys(_POOL_STATUS_FIELDS))
    return merged


def _singleton_as_row(path: Path) -> Optional[dict[str, Any]]:
    """Read a ``.anthropic_oauth.json`` as a pool-row-shaped dict, or None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not str(data.get("accessToken") or "").strip():
        return None
    return {
        "access_token": data.get("accessToken"),
        "refresh_token": data.get("refreshToken"),
        "expires_at_ms": data.get("expiresAt")}


def heal_forked_single_use_oauth_grants(provider_id: str) -> Optional[dict[str, Any]]:
    """One-time heal for installs that ALREADY forked a single-use grant into a profile.

    Forked copies are one credential with several owners: whichever profile rotated last holds the
    only live refresh token and every other copy (root included) is spent. Runs at profile
    ``load_pool()`` time for ``SINGLE_USE_REFRESH_POOL_PROVIDERS``: finds profile rows sharing
    LINEAGE with a root row (same pool id or shared token material), keeps the
    freshest rotation, writes it into ROOT when root's is older, and strips the profile's copy so
    the profile borrows root from then on. Idempotent; never touches API-key rows; never deletes a
    row with no root counterpart (an independent ``hermes -p <p> auth add`` grant, or the only
    surviving copy); reads only the two auth.json files the root fallback already reads. Returns
    ``{"adopted", "stripped_ids", "files", "providers_block"}`` when something healed, else None.
    Never raises.
    """
    if not uses_single_use_refresh_grants(provider_id):
        return None
    try:
        return _heal_forked_single_use_oauth_grants(provider_id)
    except Exception:
        logger.debug("%s: forked-OAuth heal skipped", provider_id, exc_info=True)
        return None


def _heal_forked_provider_block(
    profile_store: dict[str, Any], root_store: dict[str, Any], provider_id: str,
    lineage_proven: bool = False) -> Optional[bool]:
    """Consolidate a forked ``providers.<id>`` device-code block into root.

    *lineage_proven* carries the pool-row verdict: a profile row that matched root by copied id
    or shared tokens proves the fork even after both sides rotated past token equality. Root's
    ``load_pool()`` re-seeds its ``device_code`` row FROM this block, so leaving root's block on
    the spent pair would undo the pool-row heal on the next root load.

    Returns None when nothing matched, False when the profile copy was dropped (root already
    newest), True when the profile copy was fresher and was adopted into root.
    """
    p_providers, r_providers = profile_store.get("providers"), root_store.get("providers")
    if not (isinstance(p_providers, dict) and isinstance(r_providers, dict)):
        return None
    p_block, r_block = p_providers.get(provider_id), r_providers.get(provider_id)
    if not (isinstance(p_block, dict) and _block_tokens(p_block).get("refresh_token")
            and isinstance(r_block, dict) and r_block):
        return None

    def _flat(block: dict[str, Any]) -> dict[str, Any]:
        return {**_block_tokens(block), "last_refresh": block.get("last_refresh")}

    p_flat, r_flat = _flat(p_block), _flat(r_block)
    # Provider blocks have no stable pool-row ID. Without a shared token pair
    # component (or lineage proven by the pool rows), a common account is
    # insufficient evidence of a copied grant.
    if not lineage_proven and not any(
        p_flat.get(key) and p_flat.get(key) == r_flat.get(key)
        for key in ("access_token", "refresh_token")
    ):
        return None
    adopted = _oauth_fresher(p_flat, r_flat)
    if adopted:
        r_providers[provider_id] = dict(p_block)
    del p_providers[provider_id]
    return adopted


def _stat_sig(p: Optional[Path]) -> Optional[tuple[int, int, int, int]]:
    """File signature from ONE stat, or None when absent — a torn pair from two stats could
    leave a persisted clean mark matching a store rewritten between them."""
    try:
        st = p.stat() if p is not None else None
    except OSError:
        return None
    return file_signature(st) if st is not None else None


def _pool_rows(store: dict[str, Any], provider_id: str) -> tuple[Any, list[Any]]:
    """``(store["credential_pool"], its provider_id rows-or-[])`` — pool may be None/non-dict."""
    pool = store.get("credential_pool")
    rows = pool.get(provider_id) if isinstance(pool, dict) else None
    return pool, rows if isinstance(rows, list) else []


def read_credential_pool_slice(provider_id: str) -> tuple[list[Any], bool]:
    """Read rows and their ownership from the same fallback decision."""
    from hermes_cli.auth import _load_auth_store, _load_global_auth_store
    from hermes_cli.auth_plugin_providers import pool_is_per_profile

    _, local = _pool_rows(_load_auth_store(), provider_id)
    if local or pool_is_per_profile(provider_id):
        return list(local), False
    _, root = _pool_rows(_load_global_auth_store(), provider_id)
    return list(root), bool(root)


@overload
def read_credential_pool(provider_id: str) -> list[Any]: ...


@overload
def read_credential_pool(provider_id: None = None) -> dict[str, Any]: ...


def read_credential_pool(provider_id: Optional[str] = None) -> dict[str, Any] | list[Any]:
    """Return the persisted credential pool, or one provider slice.

    The root store is a read-only fallback per provider only if the profile has
    no rows for that provider. Per-profile providers never use the root fallback.
    """
    from hermes_cli.auth import _load_auth_store, _load_global_auth_store
    from hermes_cli.auth_plugin_providers import pool_is_per_profile

    if provider_id is not None:
        return read_credential_pool_slice(provider_id)[0]
    pool = _load_auth_store().get("credential_pool")
    global_pool = _load_global_auth_store().get("credential_pool")
    merged = dict(pool) if isinstance(pool, dict) else {}
    if isinstance(global_pool, dict):
        for provider, rows in global_pool.items():
            existing = merged.get(provider)
            if (isinstance(rows, list) and rows and not (isinstance(existing, list) and existing)
                    and not pool_is_per_profile(provider)):
                merged[provider] = list(rows)
    return merged


def legacy_pool_row_id(provider: str, row: dict[str, Any]) -> str:
    """Derive the same identity for readers of an ID-less OAuth row."""
    identity = [provider, *(row.get(key) for key in ("source", "access_token", "refresh_token", "label", "priority"))]
    return "legacy-" + hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:32]


def identify_borrowed_pool_rows(provider: str, rows: list[Any]) -> list[Any]:
    return [{**row, "id": legacy_pool_row_id(provider, row)} if isinstance(row, dict) and not row.get("id")
            else row for row in rows]


def root_supplies_pool_grant(root: Path, provider: str, row_id: str, source: str) -> bool:
    """Check the cached grant under the root lock and give any matched legacy row its ID."""
    from agent.credential_pool import SOURCE_MANUAL, STATUS_DEAD, _TOKENS_SINGLETON_PROVIDERS
    from hermes_cli.auth import _entry_ids, _load_auth_store, _provider_state_in, _save_auth_store

    store = _load_auth_store(root)
    _, rows = _pool_rows(store, provider)
    row = _entry_ids(rows).get(row_id)
    if row is None and row_id.startswith("legacy-"):
        matches = [item for item in rows if isinstance(item, dict) and not item.get("id")
                   and legacy_pool_row_id(provider, item) == row_id]
        if len(matches) != 1:
            return False
        row = matches[0]
    if row is not None:
        eligible = (row.get("source", SOURCE_MANUAL) == source
                    and row.get("last_status") != STATUS_DEAD and bool(row.get("refresh_token")))
        if eligible and not row.get("id"):
            row["id"] = row_id
            _save_auth_store(store, target_path=root)
        return eligible
    if source != "device_code" or provider not in _TOKENS_SINGLETON_PROVIDERS:
        return False
    tokens = (_provider_state_in(store, provider) or {}).get("tokens")
    return isinstance(tokens, dict) and bool(tokens.get("access_token") and tokens.get("refresh_token"))


def owned_profile_reads_root_state(
        auth_store: dict[str, Any], provider_id: str, source_path: Optional[Path]) -> bool:
    """True when a profile that owns its own pool rows would seed ``providers.<id>`` from ROOT.

    Seeding that state re-copies root's single-use refresh token into the profile's pool, which
    is the fork #100339 forbids; the singleton seeders skip it."""
    from hermes_cli.auth import _global_auth_file_path, _same_path
    global_root = _global_auth_file_path()
    return bool(
        source_path is not None and global_root is not None and _same_path(source_path, global_root)
        and _pool_rows(auth_store, provider_id)[1])


def _adopt_if_fresher(
    target: dict[str, Any], candidate: dict[str, Any]) -> Optional[dict[str, Any]]:
    """*target* carrying *candidate*'s pair when the candidate rotated later, else None."""
    fresher = _oauth_fresher(candidate, target)
    return _adopt_oauth_material(target, candidate) if fresher else None


class _HealPass:
    """One heal pass over a profile store vs the root store for *provider_id*."""

    def __init__(self, profile_store, root_store, provider_id, root_singleton: Optional[Path]):
        self.profile_store, self.root_store = profile_store, root_store
        self.provider_id = provider_id
        self.summary: dict[str, Any] = {
            "adopted": False, "stripped_ids": [], "files": [], "providers_block": False}
        self.profile_changed = self.root_changed = False
        self.lineage_proven = False  # a profile pool row matched root by copied id / shared tokens
        self.p_pool, self.p_rows = _pool_rows(profile_store, provider_id)
        self.r_pool, self.r_rows = _pool_rows(root_store, provider_id)
        self.r_oauth = [r for r in self.r_rows if _is_oauth_pool_payload(r)]
        self.root_singleton = root_singleton
        self.root_singleton_row = (
            _singleton_as_row(root_singleton)
            if root_singleton is not None and root_singleton.exists() else None)

    def _adopt_root_row(self, idx: int, row: dict[str, Any]) -> None:
        merged = _adopt_if_fresher(self.r_rows[idx], row)
        if merged is not None:
            self.r_rows[idx] = merged
            self.root_changed = self.summary["adopted"] = True

    def _adopt_root_singleton(self, row: dict[str, Any]) -> None:
        merged = _adopt_if_fresher(self.root_singleton_row, row)
        if merged is not None:
            self.root_singleton_row = merged
            self.summary["adopted"] = True

    def heal_pool_rows(self) -> None:
        kept_rows: list[Any] = []
        for row in self.p_rows:
            if not _is_forkable_pool_row(self.provider_id, row):
                # API keys (and agent_key-only nous rows) are safe to duplicate
                kept_rows.append(row)
                continue
            match_idx = _find_root_counterpart(row, self.r_rows)
            if match_idx is not None:
                self.lineage_proven = True
                self._adopt_root_row(match_idx, row)
            # No root pool counterpart. Root's grant may live only in its .anthropic_oauth.json
            # (the ``hermes auth`` PKCE shape); a profile ``hermes_pkce`` row is its copy. Not
            # ``manual:hermes_pkce``: that is an ``auth add`` login the pool owns, never a copy.
            elif row.get("source") == "hermes_pkce" and self.root_singleton_row is not None and not self.r_oauth:
                self._adopt_root_singleton(row)
            else:
                # Root holds no copy of this lineage (independent account, or root never had the
                # grant): the profile's row may be the only surviving copy — leave it alone.
                kept_rows.append(row)
                continue
            self.summary["stripped_ids"].append(row.get("id"))
            self.profile_changed = True
        if self.profile_changed and isinstance(self.p_pool, dict):
            if kept_rows:
                self.p_pool[self.provider_id] = kept_rows
            else:
                self.p_pool.pop(self.provider_id, None)

    def heal_provider_block(self) -> None:
        if self.provider_id not in _DEVICE_CODE_BLOCK_PROVIDERS:
            return
        block_result = _heal_forked_provider_block(
            self.profile_store, self.root_store, self.provider_id, self.lineage_proven)
        if block_result is not None:
            self.profile_changed = self.summary["providers_block"] = True
            if block_result:
                self.root_changed = self.summary["adopted"] = True

    def forked_singleton(self, profile_singleton: Optional[Path]) -> Optional[dict[str, Any]]:
        if profile_singleton is None or not profile_singleton.exists():
            return None
        from hermes_cli.auth import _is_same_auth_store
        if self.root_singleton is not None and _is_same_auth_store(profile_singleton, self.root_singleton):
            return None  # an aliased singleton pair is one shared grant, not a fork: never self-compare/unlink
        # See #101356.
        p_single = _singleton_as_row(profile_singleton)
        root_has_grant = bool(self.r_oauth) or self.root_singleton_row is not None
        # Otherwise root has NO grant for this provider (or the file is not a grant): the
        # profile's singleton may be the only surviving copy — never delete it.
        return p_single if root_has_grant else None

    def heal_profile_singleton(self, profile_singleton: Optional[Path]) -> None:
        if profile_singleton is None or (p_single := self.forked_singleton(profile_singleton)) is None:
            return
        if self.root_singleton_row is not None:
            self._adopt_root_singleton(p_single)
        else:
            # Root only has pool rows: fold the singleton's pair into the freshest-matching
            # root pkce row, if any.
            idx = next(
                (i for i, r in enumerate(self.r_rows)
                 if _is_oauth_pool_payload(r) and _is_pkce_row(r)), None)
            if idx is not None:
                self._adopt_root_row(idx, p_single)
        try:
            profile_singleton.unlink()
            self.summary["files"].append(profile_singleton.name)
        except OSError:
            logger.debug("could not remove %s", profile_singleton, exc_info=True)

    def sync_root_singleton_with_pkce_row(self) -> None:
        """Keep root's singleton and its ``hermes_pkce``-seeded pool row in step.

        Root's next load_pool() re-seeds that row FROM the singleton file, so a stale file would
        resurrect the spent pair (and a stale row would be overwritten by a fresh file).
        """
        if not (
            self.summary["adopted"] and self.root_singleton is not None
            and self.root_singleton_row is not None):
            return
        pkce_idx = next(
            (i for i, r in enumerate(self.r_rows)
             if _is_oauth_pool_payload(r) and r.get("source") == "hermes_pkce"), None)
        if pkce_idx is None:
            return
        pkce_row = self.r_rows[pkce_idx]
        order = oauth_pair_order(pkce_row, self.root_singleton_row)
        if order == 1:
            self.root_singleton_row = _adopt_oauth_material(self.root_singleton_row, pkce_row)
        elif order == -1:
            self.r_rows[pkce_idx] = _adopt_oauth_material(pkce_row, self.root_singleton_row)
            self.root_changed = True

    @property
    def dirty(self) -> bool:
        return bool(self.profile_changed or self.root_changed or self.summary["adopted"])

    def notice(self, profile_name: str) -> str:
        summary = self.summary
        log_bits = [bit for bit, present in (
            (f"pool rows {summary['stripped_ids']}", summary["stripped_ids"]),
            (f"providers.{self.provider_id} block", summary["providers_block"]),
            (", ".join(summary["files"]), summary["files"])) if present]
        verdict = (
            "profile copy was the live pair; root updated"
            if summary["adopted"] else "root copy already newest; profile copy dropped")
        return (
            f"profile {profile_name}: consolidated forked {self.provider_id} OAuth grant "
            f"({'; '.join(log_bits) or 'no-op'}) into the root grant — {verdict}; "
            f"this profile now borrows the root grant (#100339)")


def anthropic_heal_pending() -> bool:
    """Would load_pool consolidate a grant? Don't preview a login across that ownership change."""
    from hermes_cli.auth import _auth_file_path, _global_auth_file_path, _is_same_auth_store
    from hermes_cli.auth_store_read import read_store_text

    def snapshot(path: Path) -> dict:
        # _load_auth_store backs up malformed JSON. Never enter that recovery path
        # on behalf of an identity lookup: invalid stores cannot prove a login.
        return json.loads(read_store_text(path)) if path.exists() else {}

    profile = _auth_file_path()
    local_store = snapshot(profile)
    root = _global_auth_file_path()
    if root is None or _is_same_auth_store(profile, root):
        return False
    root_store = snapshot(root)
    singleton = profile.with_name(".anthropic_oauth.json")
    if not (local_store or singleton.exists()):
        return False
    # Detached stores only: heal_pool_rows edits the dictionaries it receives. Never
    # run heal_profile_singleton (unlinks a file) or enter the commit/clean-mark path.
    preview = _HealPass(local_store, root_store, "anthropic", root.with_name(".anthropic_oauth.json"))
    preview.heal_pool_rows()
    return preview.dirty or preview.forked_singleton(singleton) is not None


def _heal_forked_single_use_oauth_grants(provider_id: str) -> Optional[dict[str, Any]]:
    from hermes_cli.auth import (
        _auth_file_path, _auth_store_lock, _global_auth_file_path, _load_auth_store,
        _is_same_auth_store, _oauth_heal_clean_marks, _oauth_heal_notices, _same_path,
        _save_auth_store)
    root_path = _global_auth_file_path()
    if root_path is None:
        return None  # classic mode: nothing to consolidate into
    if os.environ.get("PYTEST_CURRENT_TEST"):
        # Same seat belt as the write-through paths: never touch the real user's
        # ~/.hermes/auth.json from a test that forgot to isolate HOME.
        real_home_env = os.environ.get("HOME", "")
        if real_home_env and _same_path(root_path, Path(real_home_env) / ".hermes" / "auth.json"):
            return None
    profile_path = _auth_file_path()
    profile_home = profile_path.parent
    is_anthropic = provider_id == "anthropic"
    profile_singleton = profile_home / ".anthropic_oauth.json" if is_anthropic else None
    root_singleton = root_path.parent / ".anthropic_oauth.json" if is_anthropic else None

    # Hot-path short-circuit: load_pool() runs per model call. Once this profile's store was
    # verified clean for *provider_id*, skip the locked read-modify-write until one of the files
    # it reads changes.
    #
    # The ROOT store is part of the fingerprint even though only the profile side is read above:
    # this heal consolidates root -> profile, so a new forked grant appearing in ROOT must
    # invalidate the mark. The in-memory mark omitted it and got away with it because it died
    # with the process; a persisted mark would otherwise keep skipping a heal that has become
    # necessary. Sizes, inodes and ctimes ride along with the mtimes for the same reason:
    # a metadata-preserving rewrite (``rsync -t``, ``tar -p``, a restore) would otherwise leave
    # a stale mark looking current indefinitely rather than for one process.
    fingerprint = (
        str(profile_path), _stat_sig(profile_path), _stat_sig(profile_singleton),
        str(root_path), _stat_sig(root_path), _stat_sig(root_singleton),
    )
    if _oauth_heal_clean_marks.get(provider_id) == fingerprint:
        return None
    # Same check against the on-disk mark, BEFORE taking any lock: a fresh process would
    # otherwise pay two nested exclusive auth-store locks — a full AUTH_LOCK_TIMEOUT_SECONDS
    # each behind a sibling holding them — only to find nothing to consolidate.
    if _persisted_oauth_heal_fingerprint(provider_id) == _json_shape(fingerprint):
        _oauth_heal_clean_marks[provider_id] = fingerprint
        return None
    if fingerprint[1] is None and fingerprint[2] is None:
        _mark_oauth_heal_clean(provider_id, fingerprint)
        return None
    if _is_same_auth_store(profile_path, root_path):
        # The profile's auth.json IS the root store (symlink/hardlink alias — a deliberate way to
        # share one grant). Both "sides" would read the same file, every OAuth row would match
        # itself, and the strip would write through the alias and delete the shared credential.
        # Nothing to consolidate; the mtime mark keeps this off the per-call hot path.
        _mark_oauth_heal_clean(provider_id, fingerprint)
        # See #101356.
        logger.debug("%s: forked-OAuth heal skipped, %s is the root store", provider_id, profile_path)
        return None

    # Lock order: active (profile) store first, then the root source store — the same order
    # ``_provider_state_transaction`` uses.
    with _auth_store_lock():
        profile_store = (
            _load_auth_store(profile_path) if profile_path.exists() else {"providers": {}})
        with _auth_store_lock(target_path=root_path):
            root_store = _load_auth_store(root_path) if root_path.exists() else {"providers": {}}
            run = _HealPass(profile_store, root_store, provider_id, root_singleton)
            run.heal_pool_rows()
            run.heal_provider_block()
            run.heal_profile_singleton(profile_singleton)
            if not run.dirty:
                _mark_oauth_heal_clean(provider_id, fingerprint)
                return None
            run.sync_root_singleton_with_pkce_row()
            summary = run.summary
            if run.root_changed:
                if isinstance(run.r_pool, dict):
                    run.r_pool[provider_id] = run.r_rows
                else:
                    root_store["credential_pool"] = {provider_id: run.r_rows}
                _save_auth_store(root_store, target_path=root_path)
            singleton_row = run.root_singleton_row
            if summary["adopted"] and root_singleton is not None and singleton_row is not None:
                from agent.anthropic_credentials import _write_hermes_oauth_credentials
                _write_hermes_oauth_credentials(
                    singleton_row.get("access_token") or "", singleton_row.get("refresh_token"),
                    singleton_row.get("expires_at_ms"), target=root_singleton)
            if run.profile_changed and profile_path.exists():
                _save_auth_store(profile_store, target_path=profile_path)
    message = run.notice(profile_home.name)
    logger.info(message)
    _oauth_heal_notices.append(message)
    return summary
