"""Route gate for the GPT-6.3 Astra ``persistent`` reasoning level on every effort surface.

``persistent`` is in the global effort vocabulary (``hermes_constants.VALID_REASONING_EFFORTS``)
so config files and wire payloads parse it, but it is only *offered* (menus, pickers, usage lines)
and *accepted* (typed ``/reasoning persistent``, ``/model X --reasoning persistent``, TUI
``config.set reasoning``) on a route that runs GPT-6.3 Astra on an official OpenAI Responses or
ChatGPT/Codex endpoint whose account catalog does not exclude it
(:func:`agent.codex_service_tiers.persistent_offered`). Every other route never sees the word.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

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
    from agent.reasoning_effort import route_supports_persistent_reasoning

    provider = str(provider or "").strip() or None
    model = str(model or "").strip()
    base_url = str(base_url or "").strip() or None
    api_mode = str(api_mode or "").strip().lower() or None
    if api_mode in _RUNTIME_WORDS:  # an ``openai_runtime`` setting, not a resolved api_mode
        api_mode = None
    try:
        if not route_supports_persistent_reasoning(_normalized(provider), model, api_mode, base_url):
            return False
    except Exception:
        logger.debug("persistent route check failed for %s", model, exc_info=True)
        return False
    try:
        from agent.codex_service_tiers import persistent_offered
        return bool(persistent_offered(model, provider=provider, base_url=base_url))
    except Exception:
        logger.debug("persistent catalog check failed for %s", model, exc_info=True)
        return True


def _normalized(provider: Optional[str]) -> Optional[str]:
    if not provider:
        return provider
    try:
        from hermes_cli.models import normalize_provider
        return normalize_provider(provider)
    except Exception:
        return provider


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


def persistent_rejection(
    effort: Any, provider: Any, model: Any, base_url: Any = None, api_mode: Any = None,
) -> Optional[str]:
    """The user-facing refusal when ``effort`` is ``persistent`` on an incapable route, else None."""
    if not is_persistent(effort) or persistent_available(provider, model, base_url, api_mode):
        return None
    return PERSISTENT_UNAVAILABLE.format(model=str(model or "").strip() or "unknown")
