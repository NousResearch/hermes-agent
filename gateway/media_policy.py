"""Shared config→env bridge for media-delivery policy.

``validate_media_delivery_path`` reads ``HERMES_MEDIA_DELIVERY_STRICT`` (gateway.strict),
``HERMES_MEDIA_ALLOW_DIRS`` (gateway.media_delivery_allow_dirs) and
``HERMES_MEDIA_TRUST_RECENT_FILES`` (gateway.trust_recent_files).  Every delivery
entrypoint (gateway startup, ``hermes cron run``, ``hermes send``) calls
:func:`apply_media_policy_env` first so standalone paths filter under the gateway's
policy instead of silently dropping attachments in strict/allowlisted deployments.
An explicitly-set env var WINS over config.yaml, so shell overrides survive. Under a HERMES_HOME
override (a served profile's turn or cron fire) nothing is bridged: readers load that profile's config.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

logger = logging.getLogger(__name__)

_FLAG_ENVS = (
    ("strict", "HERMES_MEDIA_DELIVERY_STRICT"),
    ("trust_recent_files", "HERMES_MEDIA_TRUST_RECENT_FILES"),
)
_ALLOW_DIRS_ENV = "HERMES_MEDIA_ALLOW_DIRS"
_TRUST_RECENT_SECONDS_ENV = "HERMES_MEDIA_TRUST_RECENT_SECONDS"
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off", ""})
# strict is opt-in (off unless a known truthy value turns it on); trust_recent_files is
# opt-out (on unless a known falsy value turns it off). Both defaults match the env readers.
_FLAG_DEFAULTS = {"strict": False, "trust_recent_files": True}
# An unreadable config.yaml value takes the restrictive reading: before the shared parser,
# ``bool()`` read every non-empty string as True, so ``strict: "enabled"`` was on; falling back
# to the opt-in default would switch strict OFF on upgrade without a word.
_FLAG_FAIL_SAFE = {"strict": True, "trust_recent_files": False}


def _flag_value(value: Any, *, default: bool) -> bool:
    """One reading per flag, shared by the config path, the env readers and the bridge: a known
    truthy value is on, a known falsy one is off, anything else returns ``default``. A
    hand-edited config.yaml spells flags as strings (``strict: "false"``), where ``bool()``
    would read the quoted "false" as True. Leading and trailing quotes are dropped: before the CLI
    coerced them, ``hermes config set gateway.strict '"true"'`` stored ``'"true"'``."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().strip("\"'").strip().lower()
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    return default


def _config_flag(cfg: dict[str, Any], key: str) -> bool:
    """``key`` as read from a config.yaml ``gateway`` section: unset keeps the knob default, an
    unknown value takes the fail-safe reading (strict on, recency trust off)."""
    value = cfg.get(key)
    if value is None:
        return _FLAG_DEFAULTS[key]
    return _flag_value(value, default=_FLAG_FAIL_SAFE[key])


def _routed_gateway_cfg() -> Optional[dict[str, Any]]:
    """``gateway`` section of the ROUTED profile's config when a HERMES_HOME override is active
    (multiplexed turn), else None. The env bridge is one process-wide copy of the launch profile's
    policy, so a secondary's deliveries must read their own config instead of ``os.environ``."""
    from hermes_constants import get_hermes_home_override

    if not get_hermes_home_override():
        return None
    try:
        from hermes_cli.config import load_config_readonly

        gateway_cfg = load_config_readonly().get("gateway")
    except Exception:
        return {}
    return gateway_cfg if isinstance(gateway_cfg, dict) else {}


def media_delivery_strict() -> bool:
    cfg = _routed_gateway_cfg()
    if cfg is not None:
        return _config_flag(cfg, "strict")
    return _flag_value(
        os.environ.get(_FLAG_ENVS[0][1]), default=_FLAG_DEFAULTS["strict"]
    )


def media_delivery_allow_dirs() -> str:
    """Operator allowlist as the ``os.pathsep``-joined string the validator splits."""
    cfg = _routed_gateway_cfg()
    if cfg is not None:
        return _allow_dirs_str(cfg.get("media_delivery_allow_dirs"))
    return os.environ.get(_ALLOW_DIRS_ENV, "")


def media_delivery_trust_recent() -> bool:
    cfg = _routed_gateway_cfg()
    if cfg is not None:
        return _config_flag(cfg, "trust_recent_files")
    return _flag_value(
        os.environ.get(_FLAG_ENVS[1][1]), default=_FLAG_DEFAULTS["trust_recent_files"]
    )


def media_delivery_trust_recent_seconds() -> str:
    """Raw recency window (``""`` = validator default); the caller parses/floors it."""
    cfg = _routed_gateway_cfg()
    if cfg is not None:
        raw = cfg.get("trust_recent_files_seconds")
        return "" if raw is None else str(raw)
    return os.environ.get(_TRUST_RECENT_SECONDS_ENV, "")


def _load_gateway_cfg(config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    if config is None:
        try:
            from hermes_cli.config import load_config

            config = load_config() or {}
        except Exception:
            return {}
    gateway_cfg = config.get("gateway", {})
    return gateway_cfg if isinstance(gateway_cfg, dict) else {}


def _set_env_default(env: str, value: str) -> None:
    """Set ``env`` only when unset/empty and ``value`` is non-empty (env wins)."""
    if value and not os.environ.get(env):
        os.environ[env] = value


def _allow_dirs_str(allow_dirs: Any) -> str:
    if isinstance(allow_dirs, (list, tuple)):
        return os.pathsep.join(str(p) for p in allow_dirs if p)
    return allow_dirs if isinstance(allow_dirs, str) else ""


def apply_media_policy_env(config: Optional[dict[str, Any]] = None) -> None:
    """Bridge gateway media-policy settings from config.yaml into the env.  Idempotent,
    env-wins, never raises — a bridge failure must not break delivery (validator defaults apply).

    No-op under a HERMES_HOME override, the same gate the readers use: there they take the
    profile's own config (``_routed_gateway_cfg``), and ``os.environ`` is shared — a routed cron
    fire would hand its allowlist and strictness to the launch profile and its children."""
    try:
        from hermes_constants import get_hermes_home_override

        if get_hermes_home_override():
            return
        gateway_cfg = _load_gateway_cfg(config)
        if not gateway_cfg:
            return
        for key, env in _FLAG_ENVS:
            if gateway_cfg.get(key) is not None:
                _set_env_default(env, "1" if _config_flag(gateway_cfg, key) else "0")
        allow_dirs = gateway_cfg.get("media_delivery_allow_dirs")
        if allow_dirs:
            _set_env_default(_ALLOW_DIRS_ENV, _allow_dirs_str(allow_dirs))
    except Exception:
        logger.debug("apply_media_policy_env failed", exc_info=True)


def _served_profile_home(launch_home: Path) -> Optional[Path]:
    """The routed profile's home while a HERMES_HOME override for ANOTHER home is active (a
    multiplexed secondary's turn, delivery scope or cron fire), else None (the launch profile)."""
    from hermes_constants import get_hermes_home, get_hermes_home_override

    if not get_hermes_home_override():
        return None
    home = get_hermes_home()
    same = os.path.realpath(home) == os.path.realpath(launch_home)
    return None if same else home


def _own_cache_roots(home: Path, names: Iterable[str]) -> list[Path]:
    """``home / name`` for each cache name, minus any root that is a symlink or resolves outside
    ``home`` (a symlinked ``cache/``). Allowlisted paths skip the denylist, so a bot able to write
    its own home must not alias ``image_cache -> ~/.hermes`` into a pass for credential files; a
    symlinked HERMES_HOME as a whole (#31733) is fine, both sides are compared resolved."""
    real_home = os.path.realpath(home)
    roots = [home / name for name in names]
    return [root for root in roots if not os.path.islink(root)
            and os.path.commonpath((real_home, os.path.realpath(root))) == real_home]


def active_media_cache_roots(launch_home: Path, static_roots: Iterable[Any], launch_defaults: Iterable[Any],
                             cache_names: Iterable[str]) -> list[Path]:
    """Deliverable cache roots of the ACTIVE profile: the launch profile keeps ``static_roots``;
    a served profile gets only its own home's caches, never the launch home's ``launch_defaults``
    (roots an embedder added to ``static_roots`` stay global) and never a sibling profile's."""
    served = _served_profile_home(launch_home)
    static = [Path(r) for r in static_roots]
    if served is not None:
        defaults = {Path(r) for r in launch_defaults}
        static = [r for r in static if r not in defaults]
    return [*static, *_own_cache_roots(served or launch_home, cache_names)]
