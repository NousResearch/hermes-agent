"""Secret-scope-aware cache keys for the in-process config caches (#141857).

``load_config()``, ``load_user_config_effective()`` and the last-known-good fallback hold
*expanded* config dicts. Scoped and unscoped callers expand ``${VAR}`` against different sources
(profile ``.env`` vs ``os.environ``), so a path-only key makes them evict each other on every
crossing and re-parse / re-expand ``config.yaml`` each time. :func:`load_config_cache_key` derives
the key every one of those caches stores under: the bare path when no secret scope is active,
``"<path>\\0scope:<home>"`` when one is.
"""
from __future__ import annotations

import sys


def load_config_cache_key(path_key: str) -> str:
    """Cache key for an expanded config entry: *path_key* plus the active secret-scope home.

    Scoped and unscoped callers expand ``${VAR}`` against different sources (profile ``.env`` vs
    ``os.environ``), so a single path-only key makes them evict each other and re-parse on every
    crossing (#141857). A scoped caller gets a ``"\\0scope:<home>"`` suffix so each scope keeps its
    own entry; unscoped callers keep the bare *path_key*. The predicate here and the env lookup
    predicate read the same contextvar, so the key can never disagree with how values resolve.
    """
    ss = sys.modules.get("agent.secret_scope")
    if ss is None or ss.current_secret_scope() is None:
        return path_key
    return f"{path_key}\0scope:{ss.current_secret_scope_home() or ''}"
