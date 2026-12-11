"""Per-task model override for ``delegate_task``: ``tasks[i].model`` / ``provider`` / ``reasoning_effort``.

When a per-task override is permitted, the parent model sets these fields on the task.
They are resolved by the same engine ``/model`` uses (``hermes_cli.model_switch.
switch_model``): aliases (``haiku``, ``sonnet``), ``vendor/model`` slugs, ``--provider`` style pins, the provider's
own credentials and model validation. The result replaces the task's route credentials, so the override applies
on top of whatever the active delegation backend (``delegation.*`` config, a plugin backend) chose.

``delegation.task_model_override`` controls whether the parent follows routing instructions (``on_request``),
may choose a route itself (``agent``), or cannot override the configured route (``locked``).
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from enum import StrEnum
from typing import Any, Mapping, Optional

from agent.delegation_provider import DelegationRouteError
from utils import TRUTHY_STRINGS

logger = logging.getLogger("agent.subagents.spawn")  # log-record parity with the origin module

#: Task fields this module owns.
TASK_MODEL_FIELDS = ("model", "provider", "reasoning_effort")

# Everyday words people use for a reasoning level -> Hermes' level names (hermes_constants.VALID_REASONING_EFFORTS).
_EFFORT_SYNONYMS = {
    "light": "low", "lite": "low", "lightweight": "low", "quick": "low",
    "normal": "medium", "standard": "medium", "moderate": "medium", "med": "medium", "mid": "medium",
    "heavy": "high", "deep": "high", "hard": "high",
    "extra high": "xhigh", "extra-high": "xhigh", "extra_high": "xhigh", "x-high": "xhigh", "very high": "xhigh",
    "maximum": "max", "min": "minimal", "minimum": "minimal",
    "off": "none", "no": "none", "disabled": "none", "disable": "none", "false": "none",
}


class TaskModelPolicy(StrEnum):
    ON_REQUEST = "on_request"
    AGENT = "agent"
    LOCKED = "locked"


def task_model_policy(config: Mapping[str, Any]) -> TaskModelPolicy:
    """Read the policy, honoring legacy booleans and locking on unknown values."""
    raw = config.get("task_model_override")
    if raw is None or raw is True or (type(raw) is int and raw == 1):
        return TaskModelPolicy.ON_REQUEST
    if isinstance(raw, str):
        word = raw.strip().lower()
        if word in TRUTHY_STRINGS:
            return TaskModelPolicy.ON_REQUEST
        try:
            return TaskModelPolicy(word)
        except ValueError:
            return TaskModelPolicy.LOCKED
    return TaskModelPolicy.LOCKED


def normalize_effort(raw: Any) -> Optional[str]:
    """A level word (``low``, ``xhigh``, ``none``...) from what the model sent, synonyms included; None when empty.
    Raises :class:`DelegationRouteError` on an unknown level, so a typo never silently inherits."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    from hermes_constants import VALID_REASONING_EFFORTS, parse_reasoning_effort
    word = " ".join(str(raw).strip().lower().split())
    word = _EFFORT_SYNONYMS.get(word, word)
    parsed = parse_reasoning_effort(word)
    if parsed is None:
        raise DelegationRouteError(
            f"unknown reasoning_effort {raw!r}. Use none or one of: {', '.join(VALID_REASONING_EFFORTS)} "
            f"(\"light\" means low).")
    return "none" if parsed.get("enabled") is False else str(parsed["effort"])


def task_override_request(task: Mapping[str, Any]) -> dict[str, str]:
    """The override fields a task carries, cleaned (empty strings dropped)."""
    out: dict[str, str] = {}
    for key in TASK_MODEL_FIELDS:
        value = task.get(key)
        if value is None or isinstance(value, (bool, dict, list)):
            continue
        text = str(value).strip()
        if text:
            out[key] = text
    return out


def _base_route(route: Any, parent_agent: Any) -> tuple[str, str, str, str]:
    """``(provider, model, base_url, api_key)`` the override is resolved FROM: the backend's pinned route when it
    has one, else the parent's live route (its live endpoint and key, as an inherited child would get)."""
    from agent.subagents.config import _inherit_parent_endpoint
    creds = route.creds or {}
    if creds.get("provider"):
        return (str(creds.get("provider") or ""), str(creds.get("model") or getattr(parent_agent, "model", "") or ""),
                str(creds.get("base_url") or ""), str(creds.get("api_key") or ""))
    parent_key = getattr(parent_agent, "api_key", None)
    if not parent_key and isinstance(getattr(parent_agent, "_client_kwargs", None), dict):
        parent_key = parent_agent._client_kwargs.get("api_key")
    base_url, api_key = _inherit_parent_endpoint(parent_agent, getattr(parent_agent, "base_url", None), parent_key)
    return (str(getattr(parent_agent, "provider", "") or ""),
            str(creds.get("model") or getattr(parent_agent, "model", "") or ""),
            str(base_url or ""), str(api_key or ""))


def _switch(model: str, provider: str, base: tuple[str, str, str, str]):
    """Run the ``/model`` engine for this request against the base route; returns its ``ModelSwitchResult``."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.model_switch import switch_model
    cfg = load_config_readonly() or {}
    user_providers = cfg.get("providers") if isinstance(cfg.get("providers"), dict) else None
    custom_providers = cfg.get("custom_providers") if isinstance(cfg.get("custom_providers"), list) else None
    current_provider, current_model, current_base_url, current_api_key = base
    return switch_model(
        raw_input=model, current_provider=current_provider, current_model=current_model,
        current_base_url=current_base_url, current_api_key=current_api_key, is_global=False,
        explicit_provider=provider, user_providers=user_providers, custom_providers=custom_providers,
    )


def _tokens(text: str) -> list[str]:
    import re
    return [t for t in re.split(r"[\s._/:-]+", str(text or "").lower()) if t]


def _ends_with(haystack: list[str], needle: list[str]) -> bool:
    """The typed words are the id's tail: leading vendor/family words may be omitted (``haiku 5.5`` names
    ``claude-haiku-5-5``), trailing ones may not (``gpt-5`` never becomes ``gpt-5-mini``)."""
    return len(needle) <= len(haystack) and haystack[len(haystack) - len(needle):] == needle


def _live_catalog(provider: str) -> list:
    from hermes_cli.model_switch import list_provider_models
    return list(list_provider_models(provider) or [])


def _static_catalog(provider: str) -> list:
    from hermes_cli.models import static_catalog
    return list(static_catalog(provider) or [])


def _catalog_match(typed: str, provider: str) -> Optional[str]:
    """The one catalog id a loosely typed name means (``haiku 5.5`` / ``Claude Haiku 5.5`` -> ``claude-haiku-5-5``):
    the provider's models whose id ends with the typed words. None unless exactly one id matches (never a guess
    between models)."""
    needle = _tokens(typed)
    if not needle or not provider:
        return None
    catalog: list = []
    # Catalog lookups hit provider APIs / disk caches; a failure only means "no loose match", so the name
    # still goes to the /model engine as typed.
    for lookup in (_live_catalog, _static_catalog):
        try:
            catalog += [m for m in lookup(provider) if m not in catalog]
        except Exception:  # health: allow BLE001 -- best-effort catalog read; logged with traceback below
            logger.debug("task model override: %s failed for %s", lookup.__name__, provider, exc_info=True)
    if not catalog:
        return None
    hits = list(dict.fromkeys(m for m in catalog if isinstance(m, str) and _ends_with(_tokens(m), needle)))
    exact = [m for m in hits if _tokens(m) == needle]
    pool = exact or hits
    return pool[0] if len(pool) == 1 else None


def _resolve_creds(request: Mapping[str, str], route: Any, parent_agent: Any) -> dict[str, Any]:
    """The credential bundle for a model/provider override (same shape ``_resolve_delegation_credentials`` returns)."""
    from agent.subagents.config import _credential_bundle
    model, provider = request.get("model", ""), request.get("provider", "")
    base = _base_route(route, parent_agent)
    if not model:
        # A provider alone: its configured default model when it is the user's main provider, else ask for one.
        same = provider.strip().lower() == base[0].strip().lower()
        if same:
            model = base[1]
        else:
            raise DelegationRouteError(
                f"provider '{provider}' was given without a model. Set tasks[].model too "
                f"(e.g. model='claude-haiku-4-5', provider='{provider}').")
    try:
        # A loosely typed name ("haiku 5.5", "haiku-5.5") is mapped to the single catalog id it can only mean
        # BEFORE the /model engine sees it: that engine soft-accepts unknown ids on some providers, which would
        # build the child on a model name the API then 404s.
        exact = _catalog_match(model, provider or base[0])
        result = _switch(exact or model, provider, base)
        if not result.success and exact:
            result = _switch(model, provider, base)
    except Exception as exc:  # the /model engine's own failures become a per-task refusal, never a crash
        logger.debug("task model override: switch_model raised", exc_info=True)
        raise DelegationRouteError(f"could not resolve model {model!r}: {exc}") from exc
    if not result.success:
        where = f" on provider '{provider}'" if provider else ""
        message = " ".join(str(result.error_message or "unknown model").split())
        message = message.replace("Pick one with /model <exact-model-name>.", "Set tasks[].model to one of them.")
        raise DelegationRouteError(
            f"model {model!r}{where} is not usable: {message} Use an exact model id (the names /model "
            f"accepts), or omit model to use the default subagent model.")
    if result.warning_message:
        logger.info("delegate_task model override %s: %s", result.new_model, result.warning_message)
    target_provider = str(result.target_provider or "")
    base_provider, _, base_url, _ = base
    same_route = (not result.provider_changed and target_provider.strip().lower() == base_provider.strip().lower()
                  and (result.base_url or "").rstrip("/") == (base_url or "").rstrip("/"))
    if same_route and not (route.creds or {}).get("provider"):
        # Same provider and endpoint as an inherited route: change only the model so the child keeps the parent's
        # credential pool, request settings and fallback chain; the api_mode follows the new model.
        return {**route.creds, "model": result.new_model, "api_mode": result.api_mode or None}
    return _credential_bundle(
        result.new_model, target_provider or None, result.base_url or None, result.api_key or None,
        result.api_mode or None, dict(result.request_overrides or {}),
    )


def apply_task_model_override(route: Any, task: Mapping[str, Any], parent_agent: Any, index: int,
                              cache: dict[str, Any], config: Mapping[str, Any]) -> Any:
    """``route`` with the task's ``model`` / ``provider`` / ``reasoning_effort`` applied (unchanged when the task
    sets none). A refusal comes back as a route with ``error`` set, so only this task is refused."""
    request = task_override_request(task)
    if not request or getattr(route, "error", None):
        return route
    try:
        if task_model_policy(config) is TaskModelPolicy.LOCKED:
            raise DelegationRouteError(
                "per-task model/provider/reasoning_effort is locked by delegation.task_model_override. "
                "Resend the task without them.")
        effort = normalize_effort(request.get("reasoning_effort")) if "reasoning_effort" in request else None
        creds = route.creds
        if "model" in request or "provider" in request:
            if route.profile_home is not None:
                raise DelegationRouteError(
                    "this task is routed to a Hermes profile, whose own config picks the model; "
                    "model/provider cannot be overridden on a profile route.")
            key = json.dumps({"base": route.creds, "model": request.get("model"),
                              "provider": request.get("provider")}, sort_keys=True, default=str)
            if key not in cache:
                cache[key] = _resolve_creds(request, route, parent_agent)
            creds = cache[key]
    except DelegationRouteError as exc:
        return replace(route, error=f"Task {index}: {exc}")
    requested = {k: v for k, v in request.items() if k != "reasoning_effort"}
    if effort is not None:
        requested["reasoning_effort"] = effort
    return replace(
        route, creds=creds, reasoning_effort=effort if effort is not None else route.reasoning_effort,
        requested=requested,
    )


def describe_child_model(model: Any, provider: Any, effort: Any) -> str:
    """One human label for a child's route, e.g. ``claude-haiku-4-5 · anthropic · low``. Empty parts are omitted;
    an unset effort reads ``default``."""
    parts = [str(model).strip() if isinstance(model, str) and model.strip() else "",
             str(provider).strip() if isinstance(provider, str) and provider.strip() else ""]
    parts.append(str(effort).strip() if isinstance(effort, str) and effort.strip() else "default")
    return " · ".join(p for p in parts if p)


def reasoning_word(reasoning_config: Any) -> Optional[str]:
    """``reasoning_config`` dict -> its level word (``none`` when disabled), None when unset (provider default)."""
    if not isinstance(reasoning_config, dict):
        return None
    if reasoning_config.get("enabled", True) is False:
        return "none"
    effort = reasoning_config.get("effort")
    return effort if isinstance(effort, str) and effort else None
