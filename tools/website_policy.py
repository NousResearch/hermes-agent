"""Website access policy helpers for URL-capable tools.

Loads a user-managed website blocklist (``security.website_blocklist`` in ~/.hermes/config.yaml plus
optional shared list files) without the heavier CLI config stack. The parsed policy is cached with a
short TTL so config edits take effect quickly without re-parsing YAML on every URL check.
"""

from __future__ import annotations

import fnmatch
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from hermes_cli.managed_scope import apply_managed_overlay
from hermes_constants import get_hermes_home
from utils.booleans import parse_bool
from utils.url_safety import _normalize_hostname as _normalize_host

logger = logging.getLogger(__name__)

_DEFAULT_WEBSITE_BLOCKLIST = {"enabled": False, "domains": [], "shared_files": []}

# Without this cache a 50-URL extract would mean 51 YAML parses of config.yaml.
_CACHE_TTL_SECONDS = 30.0
_cache_lock = threading.Lock()
_cached_policy: Optional[dict[str, Any]] = None
_cached_policy_path: Optional[str] = None
_cached_policy_time: float = 0.0
# Per config path (one process serves many profiles) and never expired: used only when a reload fails.
_last_good_policies: dict[str, dict[str, Any]] = {}
# The managed config read last, ``${VAR}`` refs unexpanded (each profile expands its own). Kept apart from the
# policies above so a profile's own edits apply while that file is broken.
_last_managed_layer: dict[str, Any] = {}
_managed_layer_lock = threading.Lock()  # one read+store at a time: a slow older read must not be stored last


def _fresh_cached_policy(resolved_path: str, now: float) -> Optional[dict[str, Any]]:
    """Return the cached policy only when it belongs to this config path and is still within TTL."""
    with _cache_lock:
        if (
            _cached_policy is not None
            and _cached_policy_path == resolved_path
            and (now - _cached_policy_time) < _CACHE_TTL_SECONDS
        ):
            return _cached_policy
    return None


class WebsitePolicyError(Exception):
    """Raised when a website policy file is malformed."""


def _normalize_rule(rule: Any) -> Optional[str]:
    """Reduce a rule (bare host, URL, or ``host/path``) to a lowercase host; None for blanks/comments."""
    if not isinstance(rule, str) or not (value := rule.strip().lower()) or value.startswith("#"):
        return None
    if "://" in value:
        parsed = urlparse(value)
        value = parsed.netloc or parsed.path
    return value.split("/", 1)[0].strip().rstrip(".").removeprefix("www.") or None


def _iter_blocklist_file_rules(path: Path) -> list[str]:
    """Rules from a shared blocklist file; missing/unreadable files warn and yield nothing rather than
    raising — a bad file path must not disable all web tools."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        logger.warning("Shared blocklist file not found (skipping): %s", path)
        return []
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Failed to read shared blocklist file %s (skipping): %s", path, exc)
        return []
    return [rule for rule in map(_normalize_rule, raw.splitlines()) if rule]


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    """``None`` (empty YAML section) counts as an empty mapping; other non-dicts are errors."""
    if value is not None and not isinstance(value, dict):
        raise WebsitePolicyError(f"{label} must be a mapping")
    return value or {}


def _blocklist_section(config: dict[str, Any]) -> dict[str, Any]:
    security = _require_mapping(config.get("security", {}), "security")
    website_blocklist = _require_mapping(security.get("website_blocklist", {}), "security.website_blocklist")
    return {**_DEFAULT_WEBSITE_BLOCKLIST, **website_blocklist}


def _expand_layer(layer: dict[str, Any]) -> dict[str, Any]:
    if not layer:
        return {}
    from hermes_cli.config import expand_config_refs  # health: allow PLC0415 -- only a managed install needs the config stack here

    return expand_config_refs(layer)


def _read_managed_layer() -> dict[str, Any]:
    """The managed config.yaml, or the version this process read last when that file can't be read."""
    global _last_managed_layer
    with _managed_layer_lock:
        try:
            layer = apply_managed_overlay({}, strict=True, expand=False)
            managed = _expand_layer(layer)
        except Exception:
            logger.warning("Managed config error (keeping the managed website blocklist read last, if any)", exc_info=True)
            return _expand_layer(_last_managed_layer)
        _policy_fields(_blocklist_section(managed))  # a wrong type fails the load here and is never kept
        _last_managed_layer = layer
        return managed


def _load_policy_config(config_path: Path) -> dict[str, Any]:
    from hermes_cli.config_backend import config_exists, read_config_doc

    # Before the profile's file, so that rules the administrator takes out are gone even while that file is broken.
    managed = _read_managed_layer()
    try:
        import hermes_yaml as yaml
    except ImportError:
        logger.debug("ruamel.yaml not installed — website blocklist disabled")
        return dict(_DEFAULT_WEBSITE_BLOCKLIST)
    try:
        config = (read_config_doc(config_path) or {}) if config_exists(config_path) else {}
    except yaml.YAMLError as exc:
        raise WebsitePolicyError(f"Invalid config YAML at {config_path}: {exc}") from exc
    except OSError as exc:
        raise WebsitePolicyError(f"Failed to read config file {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise WebsitePolicyError("config root must be a mapping")
    if managed:
        from hermes_cli.config import _deep_merge  # health: allow PLC0415 -- only a managed install needs the config stack here

        config = _deep_merge(config, managed)
    return _blocklist_section(config)


def _require_type(policy: dict[str, Any], key: str, kind: type, default: Any) -> Any:
    """Typed policy field; ``None``/empty list values are coerced to ``[]`` for lists only."""
    value = policy.get(key, default)
    if kind is list:
        value = value or []
    if kind is bool and not parse_bool(value, default=True):  # quoted 'false' / 'off', 0: the user turned it off
        return False
    if not isinstance(value, kind):
        kind_name = "boolean" if kind is bool else "list"
        raise WebsitePolicyError(f"security.website_blocklist.{key} must be a {kind_name}")
    return value


def _policy_fields(policy: dict[str, Any]) -> tuple[list[Any], list[Any], bool]:
    """``(domains, shared_files, enabled)``, each checked for its type."""
    return (_require_type(policy, "domains", list, []), _require_type(policy, "shared_files", list, []),
            _require_type(policy, "enabled", bool, True))


def load_website_blocklist(config_path: Optional[Path] = None) -> dict[str, Any]:
    """Parsed website blocklist policy (``{"enabled", "rules"}``); cached for ``_CACHE_TTL_SECONDS`` for
    the default config path only — an explicit ``config_path`` (tests) bypasses and never populates it."""
    global _cached_policy, _cached_policy_path, _cached_policy_time
    default_path = get_hermes_home() / "config.yaml"
    resolved_path = str(config_path or default_path)
    now = time.monotonic()
    if config_path is None:
        cached = _fresh_cached_policy(resolved_path, now)
        if cached is not None:
            return cached
    config_path = config_path or default_path
    domains, shared_files, enabled = _policy_fields(_load_policy_config(config_path))
    pairs: list[tuple[str, str]] = [(p, "config") for p in map(_normalize_rule, domains) if p]
    for shared_file in shared_files:
        if not isinstance(shared_file, str) or not shared_file.strip():
            continue
        path = Path(shared_file).expanduser()
        path = path if path.is_absolute() else (get_hermes_home() / path).resolve()
        pairs += [(normalized, str(path)) for normalized in _iter_blocklist_file_rules(path)]
    # dict.fromkeys dedupes (pattern, source) while keeping first-seen order.
    result = {"enabled": enabled, "rules": [{"pattern": p, "source": s} for p, s in dict.fromkeys(pairs)]}
    if config_path == default_path:  # explicit paths are tests — never cache them
        with _cache_lock:
            _cached_policy, _cached_policy_path, _cached_policy_time = result, resolved_path, now
            _last_good_policies[resolved_path] = result
    return result


def _policy_after_load_error(exc: Exception) -> dict[str, Any]:
    """The rules this process last read for the active profile; an off policy when it never read any."""
    last_good = _last_good_policies.get(str(get_hermes_home() / "config.yaml"))
    logger.warning("Website policy config error (%s): %s", "keeping the rules read last" if last_good else "failing open", exc)
    return last_good or _DEFAULT_WEBSITE_BLOCKLIST


def _match_host_against_rule(host: str, pattern: str) -> bool:
    """``*.example.com`` rules glob-match; bare hosts match exactly or as a parent domain."""
    if not host or not pattern:
        return False
    if pattern.startswith("*."):
        return fnmatch.fnmatch(host, pattern)
    return host == pattern or host.endswith(f".{pattern}")


def _extract_host_from_urlish(url: str) -> str:
    """Host of ``url``; schemeless inputs (``example.com/x``) are retried as ``//url``."""
    parsed = urlparse(url)
    host = _normalize_host(parsed.hostname or parsed.netloc)
    if not host and "://" not in url:
        parsed = urlparse(f"//{url}")
        host = _normalize_host(parsed.hostname or parsed.netloc)
    return host


def check_website_access(url: str, config_path: Optional[Path] = None) -> Optional[dict[str, str]]:
    """``None`` if the URL is allowed by the blocklist policy, else block metadata (host/rule/source/message).

    On a policy error the rules this process read last stay in force (with a warning). Without any it fails
    open (warn + ``None``) so a config typo can't break all web tools — except with an explicit
    ``config_path`` (tests), where errors propagate.
    """
    # Fast path: only a fresh disabled policy for THIS profile may skip loading/host parsing.
    if config_path is None:
        default_path = get_hermes_home() / "config.yaml"
        cached = _fresh_cached_policy(str(default_path), time.monotonic())
        if cached is not None and not cached.get("enabled"):
            return None
    host = _extract_host_from_urlish(url)
    if not host:
        return None
    try:
        policy = load_website_blocklist(config_path)
    except Exception as exc:
        if config_path is not None:
            raise
        policy = _policy_after_load_error(exc)
    if not policy.get("enabled"):
        return None
    for rule in policy.get("rules", []):
        pattern, source = rule.get("pattern", ""), rule.get("source", "config")
        if _match_host_against_rule(host, pattern):
            logger.info("Blocked URL %s — matched rule '%s' from %s", url, pattern, source)
            return {
                "url": url, "host": host, "rule": pattern, "source": source,
                "message": f"Blocked by website policy: '{host}' matched rule '{pattern}' from {source}",
            }
    return None
