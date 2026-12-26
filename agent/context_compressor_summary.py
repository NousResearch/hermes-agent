"""Summary-hook dispatch and cancellation rollback for context compression."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from agent.auxiliary_client import AuxiliaryExplicitCancellation
from agent.context_compressor_prune import unfinished_outcome
from session_rules.turns import tool_call_id_variants, tool_result_id_variants

if TYPE_CHECKING:
    from agent.context_compressor import _HandoffScan

logger = logging.getLogger(__name__)


def accepts_keyword_argument(callable_obj: Any, name: str, *, explicit: bool = False, positional: int = 0) -> bool:
    """Return whether an inspectable callable accepts ``name`` as a keyword beside ``positional`` leading arguments."""
    try:
        signature = inspect.signature(callable_obj)
        taken = signature.bind_partial(*[None] * positional).arguments
    except (TypeError, ValueError):
        return False
    parameters = signature.parameters
    if name in taken:
        return False
    if not explicit and any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return True
    parameter = parameters.get(name)
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def should_compress_info_compat(
    should_compress_info: Callable[..., tuple[bool, Optional[str]]],
    prompt_tokens: Optional[int],
    ignore_cooldown: bool,
) -> tuple[bool, Optional[str]]:
    """Call an engine's ``should_compress_info`` with ``ignore_cooldown`` only when it accepts the keyword.

    Context engines built before the keyword existed override the one-argument signature; they keep
    their own gate instead of raising ``TypeError`` from a keyword they never declared.
    """
    if accepts_keyword_argument(should_compress_info, "ignore_cooldown"):
        return should_compress_info(prompt_tokens, ignore_cooldown=ignore_cooldown)
    return should_compress_info(prompt_tokens)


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


def _tool_call_name(tc: Any) -> str:
    fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
    if isinstance(fn, dict):
        return str(fn.get("name") or "")
    return str(getattr(fn, "name", "") or "")


def render_tool_call_for_summary(tc: Any, render_args: Callable[[Any], str], index: Optional[int] = None) -> str:
    """``  #N name(args)`` line for the summarizer; object-shaped calls render as ``name(...)``."""
    prefix = f"  #{index} " if index is not None else "  "
    if not isinstance(tc, dict):
        return f"{prefix}{_tool_call_name(tc) or '?'}(...)"
    fn = tc.get("function", {})
    return f"{prefix}{fn.get('name', '?')}({render_args(fn.get('arguments', ''))})"


def format_tool_result_for_summary(
    msg: dict[str, Any], call_index: dict[str, tuple[int, str]], content: str,
) -> str:
    """Format a tool result record using ``#N <name>`` when its call ID pairs with an indexed call. The row's
    ``effect_disposition`` never reaches the summarizer, so an unfinished call states it in words."""
    call_id = str(msg.get("tool_call_id") or "")
    name = str(msg.get("name") or msg.get("tool_name") or "")
    matched = next((call_index[v] for v in tool_result_id_variants(call_id) if v in call_index), None)
    call_name = ""
    if matched is not None:
        num, call_name = matched
        label = f"#{num} {name or call_name}".rstrip()
    else:
        label = f"{call_id} {name}".strip()
    disposition = msg.get("effect_disposition")
    if disposition and (outcome := unfinished_outcome(name or call_name, content, disposition)) and outcome not in content:
        content += f"\n[{outcome}]"
    return f"[TOOL RESULT {label}]: {content}"


def render_tool_calls_for_summary(
    tool_calls: list[Any],
    render_call: Callable[[Any, int], str],
    call_index: dict[str, tuple[int, str]],
    call_count: int,
) -> tuple[str, int]:
    """Render an assistant message's tool calls with sequential ``#N`` numbers and index all ID variants."""
    rendered = []
    for tc in tool_calls:
        call_count += 1
        call_name = _tool_call_name(tc)
        for variant in tool_call_id_variants(tc):
            call_index[variant] = (call_count, call_name)
        rendered.append(render_call(tc, call_count))
    return "\n[Tool calls:\n" + "\n".join(rendered) + "\n]", call_count
