"""Where a config ``${VAR}`` / ``${env:VAR}`` reference takes its value.

Profile secret scopes and multiplexing live in ``agent.secret_scope``, which the installer's tail
does not ship. A process that never loaded it has no scope bound and is not multiplexed, so its
refs read ``os.environ`` without importing it.
"""

from __future__ import annotations

import functools
import os
import sys
from contextlib import nullcontext
from typing import Any, Callable, Optional, TypeVar, cast
from hermes_cli.profile_env import is_global_env

_F = TypeVar("_F", bound=Callable[..., Any])


def _env_ref_lookup(name: str) -> Optional[str]:
    """Resolve the env var behind a ``${VAR}`` / ``${env:VAR}`` ref — plain ``os.environ`` outside
    a profile secret scope (legacy behavior for the default profile).
    Inside a scope (a multiplexed gateway turn, a secondary profile's config load, a cron job) the read goes
    through ``agent.secret_scope.get_secret``: under multiplexing a miss is a miss, never another profile's
    ``os.environ`` value (#84079). Unscoped under multiplexing, a served profile's ref (home override naming
    another home: cron recovery, log routing, sqlite settings) takes that profile's own value, and a name it
    does not hold stays unexpanded like ``get_secret`` fails closed, never the launch value (#133044, #141266).
    Globals still read ``os.environ``."""
    ss = sys.modules.get("agent.secret_scope")
    if ss is None or ss.current_secret_scope() is None:
        if ss is not None and ss.is_multiplex_active() and not is_global_env(name) and (
                ss.override_names_routed_home()):
            return ss.override_home_secret(name)
        val = os.environ.get(name)
        if val is not None:
            return val
        # Fall back to the .env file when os.environ does not carry the name yet:
        # config expansion can run before load_hermes_dotenv() installs the .env into
        # os.environ (version banners, gateway multiplexer config loads), which reported
        # every ${env:...} ref as "not set (check ~/.hermes/.env)" even though its value
        # resolves at runtime. The memoised loader is the same tokenizer the runtime
        # reads through, so this fallback cannot drift from the scoped path.
        try:
            from hermes_cli.config import load_env
            return load_env().get(name)
        except Exception:
            return None
    return ss.get_secret(name)


def one_override_scope_per_read(read: _F) -> _F:
    """Run a whole config read (expansion, env snapshot, cache-hit check) under one
    ``override_scope_read``: a served profile's secret scope is built once per read, not per ref."""

    @functools.wraps(read)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ss = sys.modules.get("agent.secret_scope")
        with ss.override_scope_read() if ss is not None else nullcontext():
            return read(*args, **kwargs)

    return cast(_F, wrapper)
