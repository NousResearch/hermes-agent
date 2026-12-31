"""The effective USER config: config.yaml + managed overlay + ``${VAR}`` expansion, no defaults.

``load_config()`` merges ``DEFAULT_CONFIG`` first, which is wrong for readers that treat a
missing key as "unset" (the gateway's presence-sensitive env bridge, ``cfg == {}`` sentinels,
cron model pinning) — so nine surfaces used to hand-roll raw-read → overlay → expand in
differing orders and none of them replayed the model-key canonicalization or the last-known-good
recovery ``load_config()`` gained. This module is that one primitive.

Order matches ``_load_config_impl``: the user layer is expanded BEFORE the managed overlay so a
managed ``${VAR}`` resolves against the process environment only (``apply_managed_overlay``
expands it) and can never be re-resolved through a profile's secret scope
(docs/design/managed-scope.md §4.1). ``read_user_config_raw`` stays the write-back primitive.
``load_user_config_raw_last_good()`` is the raw sibling for read-only callers that expand values
themselves: the user file as written, with the same last-good recovery.

:func:`load_root_config` is the published read of the ROOT home's config (``plugin_api.json``):
settings that describe the machine, not a profile (a host's public callback URL, its identity to a
managed service), live there only, and a named profile's copy may be stale or another agent's.
"""

from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from home_retirement import per_home
from agent.safe_worker_policy import worker_config_snapshot
from hermes_cli import config as _config
from hermes_cli import managed_scope
from hermes_cli.config_backend import (
    config_cache_version_or_none, read_config_doc, user_config_ignored, versioned_cache_entry)
from hermes_cli.config_env_refs import env_snapshot_current, expand_config_refs, one_override_scope_per_read
from hermes_cli.config_read_errors import FailedConfigRead, _warn_config_parse_failure, section_mapping

logger = logging.getLogger(__name__)

# path -> raw user mapping from the last successful parse in this process; served (through the
# normal pipeline) when the file is later found mid-edit as broken YAML.
_LAST_GOOD_USER_RAW: dict[str, dict[str, Any]] = per_home({})
# path -> (*user_signature, *managed_signature, effective, env_snapshot, root_is_mapping);
# see utils.file_signature.
_EFFECTIVE_CACHE: dict[str, tuple[Any, ...]] = per_home({})
# path -> (failed_file_signature, recovered_raw); caches parse-failure recovery for
# load_user_config_raw_last_good so a broken file isn't re-parsed / re-globbed on every read.
_RAW_RECOVERED: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
# Failures of the managed file already logged since its last good read: an uncached result is read again
# on every load.
_MANAGED_READ_WARNED: set[str] = set()


def _record_parsed_user_raw(config_path: Path, path_key: str, user_sig: tuple[Any, ...],
                            raw: dict[str, Any], backup: bool,
                            allow_backup: Optional[bool] = None) -> None:
    if not backup:
        return
    _config._raw_config_cache_store(path_key, user_sig, copy.deepcopy(raw))
    _LAST_GOOD_USER_RAW[path_key] = copy.deepcopy(raw)
    # Same copy load_config keeps: a fresh process recovers from it (see _recover_user_raw).
    # Only for the ACTIVE home — a read of another profile's file (doctor, TUI cwd lookup)
    # must not create backups/ inside that profile.
    write_backup = (config_path == _config.get_config_path()) if allow_backup is None else allow_backup
    if write_backup:
        from hermes_cli.config_backups import backup_config
        backup_config(config_path, "good")


def _store_effective_cache(path_key: str, cache_sig: Optional[tuple[Any, ...]], effective: dict[str, Any],
                           env_snapshot: dict[str, Any], root_is_mapping: Optional[bool],
                           recovered: bool, backup: bool) -> None:
    if not backup:
        return
    # A recovered result is never cached under the corrupt file's signature: a later
    # ``fail_closed`` caller must still see the parse error, not a cache hit.
    if cache_sig is not None and not recovered:
        _EFFECTIVE_CACHE[path_key] = (
            *cache_sig, copy.deepcopy(effective), env_snapshot, root_is_mapping,
        )
    else:
        _EFFECTIVE_CACHE.pop(path_key, None)


def _effective_cache_hit(
    path_key: str, cache_sig: tuple[Any, ...],
) -> Optional[tuple[dict[str, Any], dict[str, Any], Optional[bool]]]:
    """``(effective, env_snapshot, root_is_mapping)`` cached for ``path_key`` while ``cache_sig``
    and every referenced env value still match, else ``None``. Never mutate ``effective``."""
    payload = versioned_cache_entry(_EFFECTIVE_CACHE, path_key, cache_sig)
    if payload is None or not env_snapshot_current(payload[1]):
        return None
    return payload[0], payload[1], payload[2]


def _unlocked_effective_hit(config_path: Path, path_key: str, fail_closed: bool,
                            want_deepcopy: bool = True) -> Optional[dict[str, Any]]:
    """The cached effective config (a copy unless *want_deepcopy* is False) without taking ``_CONFIG_LOCK``, or
    ``None``.

    Same publication contract as ``_load_config_impl``: entries are replaced as whole tuples, so a
    warm read never waits behind another profile's rebuild or a save (#142145). A strict read of a
    root not yet checked as a mapping returns ``None`` so the locked path re-checks it."""
    if path_key not in _EFFECTIVE_CACHE or not (cache_sig := _config._load_config_cache_sig(config_path)[1]):
        return None
    if (hit := _effective_cache_hit(path_key, cache_sig)) is None:
        return None
    effective, _, root_is_mapping = hit
    if fail_closed and root_is_mapping is not True:
        return None
    return copy.deepcopy(effective) if want_deepcopy else effective


def _read_managed_layer() -> tuple[dict[str, Any], bool]:
    """The managed config, and whether it is missing only for the moment: after an I/O error a result
    without it must not outlive this read. A refusal lasts until the signature changes, unless it is
    already over (a Windows sharing hold)."""
    try:
        managed = managed_scope.load_managed_config(strict=True)
    except Exception as exc:  # health: allow BLE001 -- any failed read means no managed layer, never a failed start
        if str(exc) not in _MANAGED_READ_WARNED:
            _MANAGED_READ_WARNED.add(str(exc))
            logger.warning("managed scope: cannot read the managed config.yaml: %s — IGNORING it. "
                           "Admin policy from this file is NOT being applied.", exc)
        return {}, isinstance(exc, OSError) and (
            not isinstance(exc, PermissionError) or exc.filename is None or os.access(exc.filename, os.R_OK))
    _MANAGED_READ_WARNED.clear()
    return managed, False


def _overlay_read_layer(user: dict[str, Any], managed: dict[str, Any]) -> dict[str, Any]:
    """:func:`managed_scope.apply_managed_overlay` with the managed layer the caller has read. That function
    reads the file itself, and an I/O error in a second read would drop the layer unnoticed."""
    if not managed:
        return user
    try:
        layer = _config._normalize_root_model_keys(expand_config_refs(managed))
        return _config._deep_merge(*managed_scope.promote_bare_models(user, layer))
    except Exception:  # health: allow BLE001 -- as in apply_managed_overlay: a bad managed value never stops a start
        logger.warning("managed scope: failed to apply config overlay", exc_info=True)
        return user


def _effective(raw: dict[str, Any], managed: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    if "agent" in raw:  # a non-mapping `agent:` reads as {}, as in load_config (#144067)
        raw = {**raw, "agent": section_mapping(raw, "agent")}
    expanded = expand_config_refs(raw)
    user = expanded if isinstance(expanded, dict) else {}
    merged = managed_scope.apply_managed_overlay(user) if managed is None else _overlay_read_layer(user, managed)
    return _config._normalize_root_model_keys(merged if isinstance(merged, dict) else {})


def _recover_user_raw(
    config_path: Path,
    path_key: str,
    exc: Exception,
    *,
    want_deepcopy: bool = True,
    include_raw_cache: bool = False,
) -> dict[str, Any]:
    """Last-known-good raw user mapping after a parse failure: this process's newest good parse
    (raw cache first when ``include_raw_cache`` is set, then ``_LAST_GOOD_USER_RAW``), else the
    newest ``good`` copy in backups/config/, else ``{}``."""
    raw = _config._raw_config_cache_last(path_key) if include_raw_cache else None
    if raw is None:
        raw = _LAST_GOOD_USER_RAW.get(path_key)
    fallback = "last-known-good"
    if raw is None:
        from hermes_cli.config_backups import load_newest_good_backup
        raw = load_newest_good_backup(config_path)
        fallback = "last-known-good-backup"
    _warn_config_parse_failure(config_path, exc, fallback=fallback if raw is not None else "defaults")
    if raw is None:
        return {}
    return copy.deepcopy(raw) if want_deepcopy else raw


@one_override_scope_per_read
def load_user_config_effective(config_path: Optional[Path] = None, *, fail_closed: bool = False,
                               backup: bool = True, allow_backup: Optional[bool] = None,
                               want_deepcopy: bool = True) -> dict[str, Any]:
    """User ``config.yaml`` → ``${VAR}`` expansion → managed overlay → model-key canonicalization.
    NO ``DEFAULT_CONFIG`` merge: a key absent from the file (and from the managed layer) is absent
    here, so ``{}`` sentinels and presence-sensitive bridges keep working. An absent file is an
    empty user layer (the managed layer still applies). Returns a fresh deepcopy; with *want_deepcopy* False a
    warm read returns the shared cache itself: never mutate or keep it.

    Broken YAML: ``fail_closed=True`` raises the parse error, including a non-mapping YAML root
    (for callers that keep their own last-good state); otherwise the last successfully parsed
    user file — in-process first, then
    the newest ``backups/config/*.good.*`` copy — is served through the same pipeline, so a
    mid-edit torn write never silently drops user overrides (same contract as ``load_config``).
    Cached on the user + managed file signatures and the values of every referenced env var.

    ``backup=False`` skips the last-good copy of the active home's file and leaves the shared
    caches untouched, so a caller that may only read never suppresses a later default read's backup."""
    from agent.safe_worker_policy import worker_config_snapshot

    # A frozen-policy worker is detached from the profile's files: the owner-supplied
    # snapshot IS the user layer (same seam load_config / read_raw_config honour).
    snapshot = worker_config_snapshot()
    if snapshot is not None:
        return _effective(snapshot)
    if user_config_ignored():
        return _effective({})
    if config_path is None:
        config_path = _config.get_config_path()
    path_key = str(config_path)
    if (warm := _unlocked_effective_hit(config_path, path_key, fail_closed, want_deepcopy)) is not None:
        return warm
    with _config._CONFIG_LOCK:
        user_sig, cache_sig = _config._load_config_cache_sig(config_path)
        if cache_sig is not None and (hit := _effective_cache_hit(path_key, cache_sig)) is not None:
            effective, env_snapshot, root_is_mapping = hit
            if fail_closed and root_is_mapping is not True:
                # A previous non-strict read may have erased an invalid YAML root.
                loaded = read_config_doc(config_path)
                if loaded is not None and not isinstance(loaded, dict):
                    raise TypeError("config.yaml root is not a mapping")
                if backup:
                    _EFFECTIVE_CACHE[path_key] = (*cache_sig, effective, env_snapshot, True)
            return copy.deepcopy(effective)

        raw: dict[str, Any] = {}
        recovered = False
        root_is_mapping: Optional[bool] = True if user_sig is None else None
        raw_hit = _config._raw_config_cache_hit(path_key, user_sig) if user_sig is not None else None
        if raw_hit is not None:
            raw = copy.deepcopy(raw_hit)  # one parse per process, shared with read_raw_config()
            if backup:
                _LAST_GOOD_USER_RAW[path_key] = copy.deepcopy(raw)
        elif user_sig is not None:
            try:
                loaded = read_config_doc(config_path)
            except Exception as exc:
                if fail_closed:
                    raise
                raw, recovered = _recover_user_raw(config_path, path_key, exc), True
            else:
                root_is_mapping = loaded is None or isinstance(loaded, dict)
                if fail_closed and not root_is_mapping:
                    raise TypeError("config.yaml root is not a mapping")
                raw = loaded if isinstance(loaded, dict) else {}
                _record_parsed_user_raw(config_path, path_key, user_sig, raw, backup, allow_backup=allow_backup)

        if fail_closed and root_is_mapping is None:
            # Raw-config cache hits contain only normalized dicts, not the root shape.
            loaded = read_config_doc(config_path)
            if loaded is not None and not isinstance(loaded, dict):
                raise TypeError("config.yaml root is not a mapping")
            root_is_mapping = True

        env_snapshot = _config._env_ref_snapshot(raw)
        managed, momentary = _read_managed_layer()
        recovered = recovered or momentary
        if managed:
            _config._env_ref_snapshot(managed, env_snapshot)
        effective = _effective(raw, managed)
        # A ``backup=False`` read leaves the shared caches untouched so a later default read of
        # the active home still writes its last-good copy.
        _store_effective_cache(path_key, cache_sig, effective, env_snapshot, root_is_mapping, recovered, backup)
        return effective


def load_user_config_raw_last_good(
    config_path: Optional[Path] = None,
    *,
    want_deepcopy: bool = False,
) -> dict[str, Any]:
    """The user ``config.yaml`` as written (no defaults, managed overlay or ``${VAR}`` expansion),
    from the shared raw-read cache. While the file cannot be read or parsed: the last good parse
    instead (this process's, then the newest ``backups/config/*.good`` copy a ``load_config()`` or
    effective load left, else ``{}``), warned once per file signature, so a torn write never reads
    as "nothing configured". For read-only callers that expand values themselves (skill paths
    expand against the tool HOME, #12260). When *want_deepcopy* is False the result may alias the
    shared cache: never mutate."""
    if _RAW_RECOVERED and (config_path is not None or worker_config_snapshot() is None):
        target_path = config_path if config_path is not None else _config.get_config_path()
        path_key = str(target_path)
        cached = _RAW_RECOVERED.get(path_key)
        if cached is not None and cached[0] == config_cache_version_or_none(target_path):
            return copy.deepcopy(cached[1]) if want_deepcopy else cached[1]
        _RAW_RECOVERED.pop(path_key, None)

    raw = _config._read_raw_config_impl(want_deepcopy=want_deepcopy, warn=False, config_path=config_path)
    if not isinstance(raw, FailedConfigRead):
        if _RAW_RECOVERED:
            target_path = config_path if config_path is not None else _config.get_config_path()
            _RAW_RECOVERED.pop(str(target_path), None)
        return raw
    error = raw.read_error
    assert isinstance(error, Exception)
    with _config._CONFIG_LOCK:
        target_path = config_path if config_path is not None else _config.get_config_path()
        path_key = str(target_path)
        recovered = _recover_user_raw(
            target_path, path_key, error, want_deepcopy=False, include_raw_cache=True
        )
        if not isinstance(error, OSError) and raw.cache_key is not None:
            _RAW_RECOVERED[path_key] = (raw.cache_key, recovered)
        return copy.deepcopy(recovered) if want_deepcopy else recovered


class RootConfigUnavailable(RuntimeError):
    """Raised in a managed worker serving a named profile: its only config is that profile's."""


def load_root_config() -> dict[str, Any]:
    """The root home's merged config (``DEFAULT_CONFIG`` included).

    Thin facade over :meth:`hermes_cli.config_store.ConfigStore.root`: reads the root home's
    config under a root profile scope (``hydrate_secrets=False``) and raises
    :class:`RootConfigUnavailable` in a managed worker serving a named profile.
    """
    from hermes_cli.config_store import ConfigLayer, ConfigStore

    return ConfigStore.root().read(ConfigLayer.MERGED)
