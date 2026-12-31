"""A ``terminal.<setting>`` list from the effective config, built once per profile home and rebuilt when
the user's or the administrator's config file changes (``env_passthrough``, ``credential_files``)."""

import os
from typing import Any, Callable, TypeVar

from hermes_cli import managed_scope
# Only names a gateway started before an update already holds: it may load this module after the
# files on disk moved on.
from hermes_cli.config import _load_config_cache_sig, cfg_get, get_config_path

T = TypeVar("T")

_STALE = object()  # in place of a signature: matches none, so the next check reads the files


def _momentary(exc: Exception) -> bool:
    """An I/O error says nothing about the file, so nothing is remembered under its signature. A
    refused or malformed file stays that way until its signature changes, but a refusal that is
    already over was another program holding the file (Windows). config_effective has the same rule
    inline: an older process holding that module could not import it from there."""
    return isinstance(exc, OSError) and (
        not isinstance(exc, PermissionError) or exc.filename is None or os.access(exc.filename, os.R_OK))


def mark_stale(memo: dict[str, tuple[Any, T]]) -> None:
    """Make the next check of every home in *memo* read the files again. The values stay: a failed
    read falls back to them, never to the user's own list."""
    for home_key, (_, value) in list(memo.items()):
        memo[home_key] = (_STALE, value)


def config_list(memo: dict[str, tuple[Any, T]], home_key: str, setting: str, build: Callable[[list], T]) -> T:
    """*build* of the list at ``terminal.<setting>``, kept in *memo* as ``(config signature, value)``.

    The signature covers both files; a bare (mtime, size) of config.yaml missed managed edits and
    mtime-preserving replacements. An unreadable managed file changes nothing: without it the user's own
    list would replace the administrator's. For the user's file the loader's last good copy answers, and
    the value in *memo* when not even that can be had."""
    cached = memo.get(home_key)
    try:
        return _read_list(memo, home_key, setting, build, cached)
    except OSError:
        if cached is None:
            raise
        return cached[1]


def _read_list(memo: dict[str, tuple[Any, T]], home_key: str, setting: str, build: Callable[[list], T],
               cached: tuple[Any, T] | None) -> T:
    from hermes_cli.config_effective import expand_config_refs, load_user_config_effective  # health: allow PLC0415 -- an older process cannot import it; the callers go on without the list
    sig = _load_config_cache_sig(get_config_path())[1]
    if cached is not None and cached[0] == sig:
        return cached[1]
    keep = True
    try:
        managed = managed_scope.load_managed_config(strict=True)
    except Exception as exc:  # health: allow BLE001 -- any failed managed read keeps the list in force
        managed, keep = {}, not _momentary(exc)
        if cached is not None:
            if keep:
                memo[home_key] = (sig, cached[1])
            return cached[1]
    try:
        config = load_user_config_effective(fail_closed=True)
    except Exception as exc:  # health: allow BLE001 -- whatever the strict read raises, the loader's last good config answers
        keep = keep and not _momentary(exc)
        config = load_user_config_effective()
    pinned = managed.get("terminal")
    if isinstance(pinned, dict) and setting in pinned:
        # From the read above: the loader reads the file again, and may have had to go on without it.
        config = expand_config_refs({"terminal": {setting: pinned[setting]}})
    items = cfg_get(config, "terminal", setting)
    value = build(items if isinstance(items, list) else [])
    if keep:
        memo[home_key] = (sig, value)
    return value
