"""Read-time resolution of an ``auxiliary.<task>`` config block.

Built-in slot defaults come from ``DEFAULT_CONFIG``; plugin-registered tasks
(``PluginContext.register_auxiliary_task``) layer their declared ``defaults``
under the user's block and may inherit another slot via ``inherit_from``.
"""

from __future__ import annotations

import contextlib
import logging
from contextvars import ContextVar
from typing import Any, Dict

logger = logging.getLogger(__name__)

# A bypass session's (``--ignore-user-config``, safe mode) own saved ``auxiliary:`` section (code defaults
# only), set by its ``policy_scope`` so its side tasks never read the profile. None (the default) reads
# config.yaml.
_SESSION_AUXILIARY: ContextVar = ContextVar("session_auxiliary", default=None)


@contextlib.contextmanager
def session_auxiliary_scope(auxiliary):
    token = _SESSION_AUXILIARY.set(auxiliary if isinstance(auxiliary, dict) else {})
    try:
        yield
    finally:
        _SESSION_AUXILIARY.reset(token)


class PinnedRouteTimeout(float):
    """A stall retry's entry timeout, not a caller override for subsequent routes."""

    @classmethod
    def from_entry(cls, entry: dict) -> PinnedRouteTimeout | None:
        timeout = _coerce_positive_timeout(entry.get("timeout"))
        return cls(timeout) if timeout is not None else None


class AuthoritativeAuxiliaryTask(str):
    """A task name that keeps the task's non-route policy (timeout, concurrency, extra_body, fallback
    chain) but strips its route fields, so a one-shot fallback naming a complete route never inherits
    an unset endpoint/key/wire mode from the route that just failed (#113322, #130895)."""

    __slots__ = ()
    route_authoritative = True


def authoritative_auxiliary_task(task: str | None) -> str:
    return task if isinstance(task, AuthoritativeAuxiliaryTask) else AuthoritativeAuxiliaryTask(str(task or ""))


def _get_auxiliary_task_config(task: str, _seen: frozenset = frozenset()) -> dict[str, Any]:
    """Config dict for auxiliary.<task>, or {} when unavailable. Plugin-registered tasks get their
    declared defaults layered under user config (user wins); built-in defaults live in DEFAULT_CONFIG.
    A task registered with ``inherit_from`` is resolved here, at read time, over the base task's
    effective config, so it follows the base's current settings (and the active profile's config)
    until the user pins a route on the task itself. ``_seen`` guards re-registration cycles."""
    if not task:
        return {}
    config = _task_config(str(task), _seen)
    if getattr(task, "route_authoritative", False):
        return {key: value for key, value in config.items() if key not in _AUX_ROUTE_KEYS}
    return config


def _task_config(task: str, _seen: frozenset) -> dict[str, Any]:
    aux = _SESSION_AUXILIARY.get()
    if aux is None:
        try:
            from hermes_cli.config import load_config_readonly
            config = load_config_readonly()
        except ImportError:
            return {}
        aux = config.get("auxiliary", {}) if isinstance(config, dict) else {}
    task_config = aux.get(task, {}) if isinstance(aux, dict) else {}
    if not isinstance(task_config, dict):
        task_config = {}
    try:
        from hermes_cli.plugins import get_plugin_auxiliary_tasks
        entries = {e.get("key"): e for e in get_plugin_auxiliary_tasks()}
        _entry = entries.get(task)
        if _entry is not None:
            _defaults = _entry.get("defaults") or {}
            if isinstance(_defaults, dict):
                _inherit = _entry.get("inherit_from")
                if _inherit and task in _seen:
                    logger.warning("Auxiliary task %r has a circular inherit_from chain — "
                                   "ignoring inheritance", task)
                if not _inherit or task in _seen:
                    return {**_defaults, **task_config}
                base = _get_auxiliary_task_config(_inherit, _seen | {task})
                if _core_rooted(_inherit, entries) and not _holds_task_override(_entry.get("plugin")):
                    base = {k: v for k, v in base.items() if k not in _INHERITED_ROUTE_KEYS}
                return _layer_over_inherited({**base, **_defaults}, task_config)
    except Exception:  # health: allow BLE001 -- plugin discovery must never break aux config reads
        logger.debug("plugin auxiliary task lookup failed for %r", task, exc_info=True)
    return task_config


def _core_rooted(base: str, entries: dict) -> bool:
    """True when ``base`` takes its route from a core ``auxiliary.<block>``: it is one, or a plugin
    task whose inherit_from chain ends in one."""
    seen: set = set()
    while base in entries and base not in seen:
        seen.add(base)
        base = entries[base].get("inherit_from")
        if not base:
            return False
    return base not in seen


def _holds_task_override(plugin_id: Any) -> bool:
    """``plugins.entries.<id>.llm.allow_task_override``: the operator's grant to spend through a
    built-in auxiliary route (agent/plugin_llm.py)."""
    from agent.plugin_llm import _resolve_trust_policy
    return isinstance(plugin_id, str) and _resolve_trust_policy(plugin_id).allow_task_override


# The fields that together pick WHERE a call goes. They travel as one unit: a provider pinned on an
# inheriting task must never pick up the base's base_url/api_key (that would send one vendor's key
# to another's endpoint).
_AUX_ROUTE_KEYS = frozenset({"provider", "model", "base_url", "api_key", "api_mode", "key_env",
                             "api_key_env", "reasoning_effort"})
# What a plugin task inheriting a core block gets only with ``llm.allow_task_override``: the route,
# plus the fields that can steer it (``extra_body`` carries provider routing and model lists,
# ``fallback_chain`` names alternative routes). Non-route policy (timeout, ...) always inherits.
_INHERITED_ROUTE_KEYS = _AUX_ROUTE_KEYS | {"extra_body", "fallback_chain"}


def _layer_over_inherited(inherited: dict[str, Any], user: dict[str, Any]) -> dict[str, Any]:
    """Merge a task's own ``auxiliary.<task>`` block over its inherited base.

    The picker, "reset to auto" and the dashboard persist ``provider: auto`` plus ``""`` for
    model/base_url/api_key/reasoning_effort when the operator expresses no preference, so those
    placeholders mean "follow the base", not "override it with nothing". Once the operator pins a
    route (a non-auto provider, a model or a base_url) the whole route comes from the task's own
    block. Non-route keys (timeout, extra_body, ...) override per key; only ``""`` is dropped,
    never other falsy values (``reasoning_effort: false`` is an explicit choice)."""
    provider = str(user.get("provider") or "").strip().lower()
    pinned = (provider not in ("", "auto") or bool(str(user.get("model") or "").strip())
              or bool(str(user.get("base_url") or "").strip()))
    merged = {k: v for k, v in inherited.items() if not (pinned and k in _AUX_ROUTE_KEYS)}
    for key, value in user.items():
        if value == "" and not (pinned and key in _AUX_ROUTE_KEYS):
            continue
        if key == "provider" and not pinned:
            continue
        merged[key] = value
    return merged

def _coerce_positive_timeout(raw: Any) -> float | None:
    """Coerce a config ``timeout`` to a positive float, or None (rejects bools, which are ints)."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return float(raw)
    return None


def no_progress_timeout(task: str, raw: Any, default: float) -> float | None:
    """Validate the separate stream watchdog, not the overall request timeout (#108104)."""
    if raw is None:
        return None
    try:
        value = float(raw)
    except (ValueError, TypeError):
        value = 0.0
    if isinstance(raw, bool) or value <= 0:
        # Fail clearly: a typo here silently leaving the 60s default is exactly the
        # "why did my 600s request abort after 60s" confusion the key exists to remove.
        logger.warning(
            "auxiliary.%s.no_progress_timeout=%r is not a positive number of seconds; "
            "using the built-in %.0fs default", task, raw, default)
        return None
    return value


def compression_budget(effective: float, floor: float, base_url: str | None) -> float:
    """Retain explicit local task settings, or use the model-aware floor for remote calls."""
    if effective >= floor:
        return effective
    if effective > 0 and base_url:
        from agent.proxy_bypass import is_loopback_host
        from utils import base_url_hostname
        with contextlib.suppress(ValueError):  # malformed hosts keep the remote floor
            host = base_url_hostname(str(base_url))
            if host == "0.0.0.0" or is_loopback_host(host):
                return effective
    return floor
