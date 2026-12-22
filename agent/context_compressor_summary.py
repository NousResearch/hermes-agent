"""Summary-hook dispatch, grounding, and cancellation rollback for context compression."""

from __future__ import annotations

import inspect
import logging
import re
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


class SummaryDispatchMixin:
    @classmethod
    def _latest_user_task_snapshot(cls, messages: list[dict[str, Any]]) -> Optional[str]:
        """Return a deterministic task-snapshot line from the newest real user turn.
        The summarizer must not invent the active-task anchor from a prompt example or a stale prior
        summary; this grounds it in the exact compacted turns."""
        # Reuse the runtime's real-user predicate so scaffolding rows can never anchor.
        from agent.conversation_compression import _is_real_user_message
        # Cycle-safe lazy imports: this module is imported at context_compressor's top.
        from agent.context_compressor import (
            _ACTIVE_TASK_MAX_CHARS, _authored_request_text, _typed_user_text,
        )
        from agent.context_compressor import _content_text_for_contains, _redact_compaction_text
        from agent.compression_marker import elide

        for msg in reversed(messages):
            if msg.get("role") != "user" or not _is_real_user_message(msg):
                continue
            text = _redact_compaction_text(_typed_user_text(_content_text_for_contains(msg.get("content"))).strip())
            if not text:
                continue
            if len(text) > _ACTIVE_TASK_MAX_CHARS:
                # Past the cap, drop a gateway reply quote first so elision cannot keep the quote
                # and cut the request.
                text = _redact_compaction_text(_authored_request_text(msg.get("content"))) or text
            text = re.sub(r"\s+", " ", text)
            # Elide AFTER repr: repr would escape the marker's "Hermes's" and hide a copy from the
            # guard. Authored text within the cap stays whole; a longer request split out of an
            # oversized turn is restated verbatim by _reappend_inflight_user_task, not by this snapshot.
            text = repr(text) if len(text) <= _ACTIVE_TASK_MAX_CHARS else elide(repr(text), _ACTIVE_TASK_MAX_CHARS)
            return (
                f"User asked (deterministic, from compacted turns): {text}\n"
                "Historical only; newer protected-tail messages after this summary win."
            )
        return None

    @classmethod
    def _ground_historical_task_snapshot(cls, summary: str, messages: list[dict[str, Any]],
                                         previous_task_section: Optional[str] = None) -> str:
        """Force the task snapshot section to match a real user turn when possible.

        ``previous_task_section`` (iterative updates only): the task section of the summary this
        update folds. Grounding retargets the section to the newest compacted ask; when that ask is
        a different, later exchange, the earlier task-defining context would be dropped from the
        chain and every later generation (a restart resume included) works from the tail's framing
        alone. Keep both: the earlier task line(s) first, then the fresh anchor -- one section, so
        every consumer matching the heading (and the provenance validator) is unaffected."""
        from agent.context_compressor import HISTORICAL_TASK_HEADING, _HISTORICAL_TASK_SECTION_RE

        snapshot = cls._latest_user_task_snapshot(messages)
        if not snapshot:
            return summary

        # The staticmethod lives on the composing class; resolve it lazily to dodge the import cycle.
        from agent import context_compressor as _cc

        body = _cc.ContextCompressor._strip_summary_prefix(summary)
        # Keep the trailing blank line: re.sub eats it, and a glued "## " heading breaks
        # this regex on the next compaction (deleting every following section).
        carried = ""
        if previous_task_section:
            carried_body = previous_task_section.strip()
            # The fresh anchor retargets the section to the newest ask; keep the carried context
            # only when it adds something beyond that anchor.
            if carried_body and carried_body != snapshot and snapshot.splitlines()[0] not in carried_body:
                carried = (
                    f"{carried_body}\n\n"
                    "Earlier task context carried from the previous summary; the newer ask below"
                    " is what to act on now.\n\n"
                )
        replacement = f"{HISTORICAL_TASK_HEADING}\n{carried}{snapshot}\n\n"
        if _HISTORICAL_TASK_SECTION_RE.search(body):
            # Replace the first task section and drop every later one: a summarizer that emits both the
            # canonical heading and the legacy alias would otherwise leave a second, undisclaimed task section.
            seen = False

            def _collapse(_m: re.Match) -> str:
                nonlocal seen
                if seen:
                    return ""
                seen = True
                return replacement

            return _HISTORICAL_TASK_SECTION_RE.sub(_collapse, body).strip()
        return f"{replacement}{body}".strip()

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
