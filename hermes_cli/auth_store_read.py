"""Reading Hermes' own credential stores (``auth.json``, the shared Nous store) while other processes save them."""
from __future__ import annotations

import json
import os
import random
import stat
import time
from pathlib import Path

from hermes_platform.host.facts import os_family

# A reader that opens the store while another process's ``os.replace`` swaps it in, or while a scanner holds it
# without read sharing, gets a bare ``PermissionError`` on Windows (the C runtime maps the sharing violation to
# EACCES); the file is intact a moment later. ~0.5 s in all, so a genuine ACL denial still raises, just later.
_READ_RETRY_DELAYS_S = (0.02, 0.04, 0.08, 0.1, 0.1, 0.1)


def read_store_text(path: Path) -> str:
    """``path.read_text`` (``utf-8-sig``) that rides out a transient Windows sharing hold: the reader-side twin of
    ``utils.files.atomic_replace``'s rename retry. Any other error, and any error off Windows, raises at once."""
    for delay in _READ_RETRY_DELAYS_S:
        try:
            return path.read_text(encoding="utf-8-sig")
        except PermissionError:
            if os_family() != "win32":
                raise
            time.sleep(delay + random.SystemRandom().uniform(0, 0.5 * delay))  # jitter: concurrent readers decorrelate
    return path.read_text(encoding="utf-8-sig")


OPENAI_CATALOG_BASE = "https://api.openai.com/v1"
_OPENAI_NAMES = {"openai", "openai-api"}
_OPENAI_BASES = (OPENAI_CATALOG_BASE, OPENAI_CATALOG_BASE + "/")


def _local_scope(home: Path) -> bool:
    from agent.secret_scope import current_secret_scope, current_secret_scope_home, is_multiplex_active
    from hermes_cli.profile_env import is_process_home
    from hermes_scope import current_scope

    scope = current_scope()
    if scope is not None and scope.home() != str(home):
        return False
    if current_secret_scope() is None:
        return scope is None and not is_multiplex_active()
    owner = current_secret_scope_home()
    if owner is not None:
        return Path(owner) == home
    # Launch-profile RPCs deliberately omit the foreign-home stamp. Require the matching
    # runtime scope as well as the process's own home; an unstamped mapping alone is not enough.
    return scope is not None and is_process_home(home)


def _default_openai_route(env_url: str) -> bool:
    from hermes_cli.auth import BUILTIN_PROVIDER_IDS
    from hermes_cli.config_store import ConfigLayer, ConfigStore, OnReadError

    # A fallback after a failed config read is not evidence that the account uses the vendor host.
    cfg = ConfigStore.active().read(ConfigLayer.MERGED, on_error=OnReadError.RAISE, readonly=True, backup=False)
    model = cfg.get("model", {})
    if isinstance(model, str):
        model = {}
    declared = cfg.get("providers", {})
    custom = cfg.get("custom_providers", [])
    if not isinstance(model, dict) or not isinstance(declared, dict) or not isinstance(custom, list):
        return False
    configured = model.get("base_url"), model.get("inference_base_url"), cfg.get("inference_base_url")
    provider = str(model.get("provider", "")).strip().lower()
    # The picker can list OpenAI alongside a different built-in with no route override.
    if provider not in _OPENAI_NAMES | {"", "auto"} and (any(configured) or provider not in BUILTIN_PROVIDER_IDS):
        return False
    if any(str(name).strip().lower() in _OPENAI_NAMES for name in declared):
        return False
    if any(not isinstance(row, dict) or str(row.get("name")).strip().lower() in _OPENAI_NAMES for row in custom):
        return False
    # Even a canonical environment override must not hide a configured relay.
    return all(url in (None, "", *_OPENAI_BASES) for url in (env_url, *configured))


def _manual_openai_key(rows: list[dict]) -> str:
    from agent.credential_pool import AUTH_TYPE_API_KEY, SOURCE_MANUAL, STATUS_OK, PooledCredential
    from agent.credential_pool_selection import eligible_pool_entries

    # Hydration defaults missing provenance to a manual API key. Keep the originals and pass
    # the *whole* pool to eligibility: the cooldown for a sole credential can be different.
    if not all(isinstance(row, dict) and row.get("source") and row.get("auth_type")
               and isinstance(row.get("access_token"), str) and row["access_token"] for row in rows):
        return ""
    entries = [PooledCredential.from_dict("openai-api", row) for row in rows]
    eligible = eligible_pool_entries(entries)
    if len(eligible) != 1:
        return ""
    entry = eligible[0]
    raw = next((row for row, item in zip(rows, entries) if item is entry), {})
    if raw.get("source") != SOURCE_MANUAL or raw.get("auth_type") != AUTH_TYPE_API_KEY:
        return ""
    if raw.get("provider", "openai-api") != "openai-api" or entry.last_status not in (None, STATUS_OK):
        return ""
    if entry.refresh_token or entry.base_url not in _OPENAI_BASES:
        return ""
    if any(url not in (None, "", *_OPENAI_BASES) for url in (entry.inference_base_url, raw.get("api_base"))):
        return ""
    key = entry.access_token
    return key if key.isascii() and key.isprintable() and " " not in key else ""


def read_local_openai_catalog_key(env_url: str) -> str:
    """Read one unambiguous local key for the canonical catalog only. Never borrow, rotate or repair."""
    from hermes_cli.auth import _auth_file_path
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_yaml import YAMLError

    try:
        path = _auth_file_path()
        if not _local_scope(path.parent) or path.parent.resolve(strict=True) != path.parent:
            return ""
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or not _default_openai_route(env_url):
            return ""
        store = json.loads(read_store_text(path))
        after = path.lstat()
        if not os.path.samestat(before, after) or after.st_nlink != 1 or before.st_mtime_ns != after.st_mtime_ns:
            return ""
        if not isinstance(store, dict):
            return ""
        pool = store.get("credential_pool")
        rows = pool.get("openai-api") if isinstance(pool, dict) else None
        return _manual_openai_key(rows) if isinstance(rows, list) and rows else ""
    except (OSError, RuntimeError, TypeError, ValueError, OverflowError, YAMLError, ConfigBackendUnavailable):
        return ""
