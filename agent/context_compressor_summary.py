"""Summary-hook dispatch and cancellation rollback for context compression."""

from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from agent.auxiliary_client import AuxiliaryExplicitCancellation

if TYPE_CHECKING:
    from agent.context_compressor import _HandoffScan

logger = logging.getLogger(__name__)


def accepts_keyword_argument(callable_obj: Any, name: str) -> bool:
    """Return whether an inspectable callable accepts ``name`` as a keyword."""
    try:
        parameters = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return False
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return True
    parameter = parameters.get(name)
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


_SUMMARY_ROUTE_KEYS = frozenset({"model", "service_tier"})


def _valid_summary_route(result: Any) -> bool:
    """A ``summary_route`` result Hermes will act on: only ``model`` (a plain id) and an optional
    ``service_tier`` string. Anything else, including a provider, endpoint or key, is ignored."""
    if not isinstance(result, dict) or not result or set(result) - _SUMMARY_ROUTE_KEYS:
        return False
    model = result.get("model")
    if not isinstance(model, str) or not model.strip() or len(model) > 200 or any(c.isspace() for c in model.strip()):
        return False
    tier = result.get("service_tier")
    return tier is None or (isinstance(tier, str) and bool(tier.strip()))


def _verified_service_tier(model: str, provider: str, base_url: Any, requested: Any) -> str:
    """``requested`` when Hermes's fast-mode table resolves that same tier for ``model`` on this route."""
    if not isinstance(requested, str) or not requested.strip():
        return ""
    try:
        from hermes_cli.models import resolve_fast_mode_overrides
        overrides = resolve_fast_mode_overrides(model, provider=provider, base_url=base_url or None)
    except Exception:  # a plugin-facing boundary: an unknown model must not break the summary
        logger.debug("summary_route: fast-mode lookup failed for %s/%s", provider, model, exc_info=True)
        return ""
    tier = (overrides or {}).get("service_tier")
    if not isinstance(tier, str) or tier != requested.strip():
        logger.debug("summary_route: dropping service_tier=%s for %s/%s (route offers %s)",
                     requested, provider, model, tier)
        return ""
    return tier


class SummaryDispatchMixin:
    def adopt_main_credential(self, agent: Any) -> None:
        """Point the compressor's main-route key at the key ``agent`` sends right now (#138469).

        The summary call carries a copy of the main route's key (``main_runtime``, and the pinned route
        once the aux model fell back). Pool rotation and out-of-process refreshes move the agent's key
        without moving that copy; Anthropic revokes a rotated OAuth token, so the copy 401s every
        compaction while the main loop keeps working. Only a copy of the SAME provider and endpoint is
        replaced: a compressor tracking another route keeps its own key.
        """
        from hermes_cli.route_identity import normalize_route_base_url

        anthropic = getattr(agent, "api_mode", None) == "anthropic_messages"
        live = getattr(agent, "_anthropic_api_key" if anthropic else "api_key", None) or getattr(agent, "api_key", None)
        if not live or live == self.api_key:
            return
        same_provider = str(self.provider or "").strip().lower() == str(getattr(agent, "provider", "") or "").strip().lower()
        if same_provider and normalize_route_base_url(self.base_url) == normalize_route_base_url(
                getattr(agent, "base_url", "")):
            self.api_key = live

    def _clear_fallback_latch_after_access_error(self) -> None:
        """An auth/quota error on the already-pinned main route: drop the latch so the next attempt
        re-reads ``auxiliary.compression`` instead of re-pinning a dead main route for hours (#138469)."""
        if getattr(self, "_summary_model_fallen_back", False):
            self._summary_model_fallen_back = False
            logger.info("Compression: main-route summary hit an auth/quota error; auxiliary.compression applies again")

    def _apply_summary_route(self, call_kwargs: dict, pinned: Optional[dict[str, Any]] = None) -> None:
        """Pin the summary route onto ``call_kwargs`` for both compression entry points.

        After a fallback, an omitted route is NOT "use the main model": ``call_llm`` re-resolves
        ``auxiliary.compression`` from config — the model that just failed — and a second fallback
        is refused, so every later attempt aborts (#123362). Name the main runtime explicitly.
        A stall-fallback ``pinned`` route replaces the whole route: merged over the main runtime, the
        main api_key/base_url would ride into the fallback entry's call (to its host, or instead of it).
        The main route is complete even with empty fields: an authoritative task keeps compression
        policy but never fills an unset endpoint/key/wire mode from the failed aux route (#130895).
        """
        if pinned:
            # Clear first: a keyless pin (local server) resolves its own credential, never the main one.
            for key in ("provider", "model", "base_url", "api_key", "api_mode"):
                call_kwargs.pop(key, None)
            call_kwargs.update(pinned)
            return
        if self.summary_model:
            call_kwargs["model"] = self.summary_model
            return
        if not getattr(self, "_summary_model_fallen_back", False):
            self._apply_plugin_summary_route(call_kwargs)
            return
        from agent.auxiliary_task_config import authoritative_auxiliary_task

        call_kwargs["task"] = authoritative_auxiliary_task(call_kwargs.get("task") or "compression")
        for key, value in (
            ("provider", self.provider),
            ("model", self.model),
            ("base_url", self.base_url),
            ("api_key", self.api_key),
            ("api_mode", getattr(self, "api_mode", "")),
        ):
            if value:
                call_kwargs[key] = value

    def _apply_plugin_summary_route(self, call_kwargs: dict) -> None:
        """``summary_route`` plugin hook: let a plugin pick the summary model on the main route.

        Asked only when nothing else chose the route: no stall pin, no ``summary_model`` override, no
        main-model fallback latch, and ``auxiliary.<task>`` left on ``provider: auto`` with no model or
        base URL (a user pin always wins). The payload is the main route's identity only (no base URL,
        key or conversation content). The first valid ``{"model": str, "service_tier"?: str}`` wins; the
        call then runs on the main provider, endpoint and key with that model, so a plugin can choose a
        model but never an account. ``service_tier`` is kept only when Hermes's own fast-mode table
        resolves the same tier for that model on this route. A failed summary takes the existing
        one-shot retry on the main model, which the hook does not route. Fails open."""
        provider = str(getattr(self, "provider", "") or "").strip()
        model = str(getattr(self, "model", "") or "").strip()
        base_url = getattr(self, "base_url", "") or ""
        if not provider or not model:
            return
        task = call_kwargs.get("task") or "compression"
        try:
            from agent.auxiliary_task_config import _get_auxiliary_task_config
            task_config = _get_auxiliary_task_config(str(task))
        except Exception:  # unreadable config: summarize as configured rather than guess a route
            logger.debug("summary_route: auxiliary.%s unreadable; hook not asked", task, exc_info=True)
            return
        configured = str(task_config.get("provider") or "auto").strip().lower()
        if configured != "auto" or task_config.get("model") or task_config.get("base_url"):
            return
        try:
            from hermes_cli.plugins import invoke_hook
            results = invoke_hook(
                "summary_route", session_id=getattr(self, "_session_id", "") or "", task=str(task),
                provider=provider, model=model, api_mode=str(getattr(self, "api_mode", "") or ""),
            )
        except Exception:
            logger.debug("summary_route hook failed; summarizing as configured", exc_info=True)
            return
        route = next((r for r in results or [] if _valid_summary_route(r)), None)
        if route is None:
            return
        chosen = route["model"].strip()
        tier = _verified_service_tier(chosen, provider, base_url, route.get("service_tier"))
        if chosen == model and not tier:
            return
        from agent.auxiliary_task_config import authoritative_auxiliary_task

        call_kwargs["task"] = authoritative_auxiliary_task(task)
        for key, value in (
            ("provider", provider),
            ("model", chosen),
            ("base_url", base_url),
            ("api_key", getattr(self, "api_key", "")),
            ("api_mode", getattr(self, "api_mode", "")),
        ):
            if value:
                call_kwargs[key] = value
        if tier:
            call_kwargs["extra_body"] = {**(call_kwargs.get("extra_body") or {}), "service_tier": tier}
        logger.info("Compression summary route from a summary_route hook: provider=%s model=%s tier=%s",
                    provider, chosen, tier or "default")

    def _summarize_window(
        self, messages: list[dict[str, Any]], turns_to_summarize: list[dict[str, Any]], scan: _HandoffScan,
        focus_topic: Optional[str], memory_context: str, bypass_cooldown: bool,
    ) -> Optional[str]:
        """Run the summary LLM; a cancellation rolls back the handoff scan's self-heal mutation first.
        A deterministic pin (repeated stall, #112420) skips the LLM: ``None`` lets Phase 3 insert the static
        fallback summary, or abort under ``abort_on_summary_failure`` exactly like a failed summary call."""
        from agent.context_compressor import take_deterministic_summary_pin
        if take_deterministic_summary_pin():
            # A detached stale attempt must not stamp error state or mutate the shared telemetry dict
            # the fallback owns; unwind as a cancellation before any write lands.
            from agent.conversation_compression import _raise_if_stale_attempt

            _raise_if_stale_attempt(self)
            # Surfaces through the fallback summary's reason line and the host's one-shot user warning.
            self._last_summary_error = (
                "summary model stalled on every route; deterministic fallback summary inserted"
            )
            telemetry = getattr(self, "_active_compression_telemetry", None)
            if isinstance(telemetry, dict):
                telemetry["failure_class"] = "stall_deterministic_fallback"
            return None
        # Focus-topic derivation scans user turns; only pay when a summary is generated.
        summary_kwargs: dict[str, Any] = {
            "focus_topic": focus_topic or self._derive_auto_focus_topic(messages),
            "memory_context": memory_context,
        }
        if accepts_keyword_argument(self._generate_summary, "bypass_cooldown"):
            summary_kwargs["bypass_cooldown"] = bypass_cooldown
        try:
            return self._generate_summary(turns_to_summarize, **summary_kwargs)
        except AuxiliaryExplicitCancellation:
            # Cancellation is a true no-op: restore the scan's mutation before the exception escapes.
            # Guard by THIS attempt's ownership: a detached stale attempt (a fallback already claimed
            # and is working the compressor) must not revert summary state the newer attempt advanced.
            # The caller's own generation rides a ContextVar because shared compressor attributes can
            # only name the current owner, never the caller's attempt. Working-attempt comparison (not
            # the entry generation) so a no-op claim does not suppress the owning attempt's rollback.
            from agent.conversation_compression import _caller_attempt_is_current

            if _caller_attempt_is_current(self):
                self._previous_summary = scan.previous_summary_before
                self._summary_has_user_turn = scan.has_user_turn_before
            raise
