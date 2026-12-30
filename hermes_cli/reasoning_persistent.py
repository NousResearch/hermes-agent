"""Route gate for the GPT-6.3 Astra ``persistent`` reasoning level on every effort surface.

``persistent`` is in the global effort vocabulary (``hermes_constants.VALID_REASONING_EFFORTS``)
so config files and wire payloads parse it, but it is only *offered* (menus, pickers, usage lines)
and *accepted* (typed ``/reasoning persistent``, ``/model X --reasoning persistent``, TUI
``config.set reasoning``) on a route that runs GPT-6.3 Astra on an official OpenAI Responses or
ChatGPT/Codex endpoint whose account catalog does not exclude it
(:func:`agent.codex_service_tiers.persistent_offered`). Every other route never sees the word.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

PERSISTENT = "persistent"
# ``model.openai_runtime`` values callers may hand over in place of a resolved api_mode.
_RUNTIME_WORDS = frozenset({"auto", "hermes", "default"})

PERSISTENT_UNAVAILABLE = (
    "Persistent reasoning is only available for GPT-6.3 Astra on OpenAI or ChatGPT/Codex routes "
    "(current model: {model})."
)


def persistent_available(
    provider: Any, model: Any, base_url: Any = None, api_mode: Any = None,
) -> bool:
    """Whether ``persistent`` may be offered/accepted on ``(provider, model, base_url, api_mode)``.
    A known api_mode outside the Responses/app-server family rules it out; the rest is
    :func:`persistent_offered` (route + the Codex account catalog). Fails closed on a lookup error
    only after the static route check: an unreadable catalog never hides it from a capable route."""
    from agent.codex_service_tiers import persistent_offered
    from agent.reasoning_effort import is_gpt63_astra_model

    if not is_gpt63_astra_model(str(model or "")):
        return False
    mode = str(api_mode or "").strip().lower()
    if mode and mode not in _RUNTIME_WORDS and mode not in {"codex_responses", "codex_app_server"}:
        return False
    return persistent_offered(model, provider=provider, base_url=base_url)


def filter_persistent(
    levels: Iterable[str], provider: Any, model: Any, base_url: Any = None, api_mode: Any = None,
) -> tuple[str, ...]:
    """``levels`` without ``persistent`` unless the route offers it."""
    levels = tuple(levels)
    if PERSISTENT not in levels or persistent_available(provider, model, base_url, api_mode):
        return levels
    return tuple(lv for lv in levels if lv != PERSISTENT)


def is_persistent(effort: Any) -> bool:
    return str(effort or "").strip().lower() == PERSISTENT


def ordinary_reasoning_config(config: Any, model: Any = "") -> Optional[dict]:
    """The ordinary effort of a chat whose selected level is ``persistent``, for every request that
    does not run Persistent: the profile's configured effort for ``model`` (*config* is its loaded
    ``config.yaml``) when that is not ``persistent`` itself, otherwise None, the unset effort, for
    which a route sends the model's own default. Never ``max`` by clamping, never ``disabled``."""
    from hermes_constants import resolve_reasoning_config

    resolved = resolve_reasoning_config(config if isinstance(config, dict) else {}, str(model or ""))
    return None if isinstance(resolved, dict) and is_persistent(resolved.get("effort")) else resolved


def alias_reasoning_config(
    effort: Any, provider: Any, model: Any, base_url: Any = None, api_mode: Any = None,
) -> Optional[dict]:
    """A ``/model`` alias's ``reasoning_effort`` as a reasoning config for the route it resolved to; None
    when it names no level, or names ``persistent`` where the route does not offer it."""
    from hermes_constants import parse_reasoning_effort

    config = parse_reasoning_effort(effort)
    refused = config and persistent_rejection(config.get("effort"), provider, model, base_url, api_mode)
    return None if refused else config


def persistent_rejection(
    effort: Any, provider: Any, model: Any, base_url: Any = None, api_mode: Any = None,
) -> Optional[str]:
    """The user-facing refusal when ``effort`` is ``persistent`` on an incapable route, else None."""
    if not is_persistent(effort) or persistent_available(provider, model, base_url, api_mode):
        return None
    return PERSISTENT_UNAVAILABLE.format(model=str(model or "").strip() or "unknown")
