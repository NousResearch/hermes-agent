"""Read-time resolution of an ``auxiliary.<task>`` config block.

Built-in slot defaults come from ``DEFAULT_CONFIG``; plugin-registered tasks
(``PluginContext.register_auxiliary_task``) layer their declared ``defaults``
under the user's block and may inherit another slot via ``inherit_from``.
"""

from __future__ import annotations

import contextlib
import logging
import os
from contextvars import ContextVar
from typing import Any, Dict

from agent.secret_scope import UnscopedSecretError, get_secret
from hermes_cli.config_providers import _canonical_api_mode

logger = logging.getLogger(__name__)

SUPPORTS_AUXILIARY_SESSION_MODEL = True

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
    if config.get("use_session_model") is True:
        return {key: value for key, value in config.items() if key not in _SESSION_MODEL_IGNORED_KEYS}
    return config


def _scoped_key_env(name: str) -> str:
    """Read a provider API key (or its paired base-URL) env var through the profile secret scope.

    In agent turns the scope's verdict is authoritative (a scoped miss must not borrow another
    profile's key); only the unscoped default-profile path (``UnscopedSecretError``) reads
    ``os.environ`` -- any other scope failure propagates instead of borrowing the ambient env.
    """
    if not name:
        return ""
    try:
        return (get_secret(name) or "").strip()
    except UnscopedSecretError:
        return (os.getenv(name) or "").strip()


def _task_route_fields(
    task_config: dict[str, Any],
) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    """Read the configured route, resolving a scoped key and canonical transport."""
    cfg_provider = str(task_config.get("provider", "")).strip() or None
    cfg_model = str(task_config.get("model", "")).strip() or None
    cfg_base_url = str(task_config.get("base_url", "")).strip() or None
    cfg_api_key = str(task_config.get("api_key", "")).strip() or None
    if not cfg_api_key:  # key_env → env var when api_key is not set directly
        cfg_key_env = str(task_config.get("key_env") or task_config.get("api_key_env") or "").strip()
        if cfg_key_env:
            cfg_api_key = _scoped_key_env(cfg_key_env) or None
    # User-facing spellings (``responses``, ``anthropic``, …) canonicalize here so every
    # branch downstream compares against the transport names only (#39750).
    resolved_api_mode = _canonical_api_mode(str(task_config.get("api_mode") or "")).lower() or None
    return cfg_provider, cfg_model, cfg_base_url, cfg_api_key, resolved_api_mode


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
_AUX_ROUTE_KEYS = frozenset({"provider", "model", "base_url", "api_key", "api_mode", "key_env", "use_session_model",
                             "api_key_env", "reasoning_effort"})
_SESSION_MODEL_IGNORED_KEYS = (_AUX_ROUTE_KEYS - {"use_session_model"}) | {"extra_body"}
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
    pinned = (user.get("use_session_model") is True or provider not in ("", "auto") or bool(str(user.get("model") or "").strip())
              or bool(str(user.get("base_url") or "").strip()))
    merged = {k: v for k, v in inherited.items() if not (pinned and k in _AUX_ROUTE_KEYS)}
    for key, value in user.items():
        if value == "" and not (pinned and key in _AUX_ROUTE_KEYS):
            continue
        if key == "provider" and not pinned:
            continue
        merged[key] = value
    return merged
