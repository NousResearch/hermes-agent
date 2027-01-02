"""Warm prompt-cache fork for prepared compaction summaries.

A prepared summary that runs on the chat's own route can ask for it after the rows it covers, so the provider
reads them from the chat's prompt cache (``agent.side_question_request.ask_text_only``) instead of a repacked
prompt. The fork only obtains the text: ``ContextCompressor._generate_summary`` writes the instructions, and
redacts, bounds and grounds the reply as it does its own.

:func:`plan_warm_fork` is the one decision. It refuses (None) unless the cache is certain to serve the shorter
prefix, compression follows the chat's route, and the replayed rows say what the summarizer's own input would.
A refusal, or a reply that is not a complete summary, leaves the standard summary call to run.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from agent.compaction.summary_input import TYPED_TURNS_POINTER

# Guaranteed cache warmth the fork needs left when it is planned.
WARM_FORK_TTL_MARGIN_SECONDS = 30.0
# Stands where the standard request puts the serialized turns.
WARM_FORK_TURNS_POINTER = (
    f"{TYPED_TURNS_POINTER}\n[This message is the summarization request, not one of those turns. Do not call any "
    "tool and do not continue the work above: reply with the structured summary only.]"
)
_SUMMARY_HEADING = re.compile(r"(?m)^##\s")


def _compression_follows_chat(agent: Any, compressor: Any) -> bool:
    """Whether the standard summary call would go where the chat goes, asked the same way. The fork carries the
    chat's endpoint, key and request settings, so any that ``auxiliary.compression`` sets needs the standard call."""
    from agent.auxiliary_client import _resolve_task_provider_model
    from agent.auxiliary_task_config import _INHERITED_ROUTE_KEYS, _get_auxiliary_task_config

    config = _get_auxiliary_task_config("compression")
    settings = _INHERITED_ROUTE_KEYS - {"provider", "model", "base_url", "api_mode"}
    if any(config.get(key) not in (None, "", {}, []) for key in settings):
        return False
    provider, model, base_url, _key, api_mode = _resolve_task_provider_model("compression")
    model = compressor.summary_model or model
    provider_l = provider.lower()
    inherits_provider = provider_l in ("auto", "main")
    return (
        not base_url
        and (inherits_provider or provider_l == str(agent.provider or "").lower())
        and ((not model and inherits_provider) or (bool(model) and model.lower() == str(agent.model or "").lower()))
        and (not api_mode or api_mode == agent.api_mode)
    )


def _cache_serves_prefix(agent: Any, now: float) -> bool:
    """Whether the chat's cache is certain to serve a shorter prefix of it, without the fork evicting it.

    Only an automatic prefix cache serves one. An Anthropic-spec entry is read at the breakpoints it was written
    at, usually the newest rows, and the clock does not record where they are: a fork that ends before them would
    write its history again at the surcharge. A server with one slot per conversation loses the chat's prefix."""
    from agent.prompt_cache_clock import CacheEvent, cache_certainly_warm, cache_window
    from agent.prompt_cache_scope import is_slot_keyed_cache_route
    from agent.prompt_suggestion import _on_local_server

    if not cache_certainly_warm(cache_window(agent), now=now + WARM_FORK_TTL_MARGIN_SECONDS):
        return False
    event = agent._prompt_cache_clock
    return (
        isinstance(event, CacheEvent) and event.route_class == "openai_spec"
        and not is_slot_keyed_cache_route(agent.provider, agent.model, agent.base_url)
        and not _on_local_server(agent)
    )


def _replays_as_summarized(compressor: Any, prefix: list[dict[str, Any]], turns: list[dict[str, Any]]) -> bool:
    """Whether the model would read *prefix* as the summarizer reads *turns*. The replay drops a trailing tool
    round, rewrites interrupted tool results and expired confirmations, and cannot carry the labels the summarizer
    puts on runtime notices and on rows older than the previous summary. A blank echo, which the window was
    planned without, is a user row nobody wrote and refuses too."""
    from agent.compaction._scaffolding import is_user_role_scaffolding
    from agent.compaction.assembly import canonicalize_replay_history, is_before_summary
    from agent.side_question import trim_snapshot_for_fork

    if not prefix or len(trim_snapshot_for_fork(prefix)) != len(prefix) or canonicalize_replay_history(prefix) != prefix:
        return False
    if any(map(is_before_summary, turns)):
        return False
    if any(row.get("api_content") not in (None, "") and row.get("api_content") != row.get("content") for row in prefix):
        return False
    turns_by_call_id = {
        row.get("tool_call_id"): row.get("content")
        for row in turns if row.get("role") == "tool" and row.get("tool_call_id")
    }
    if any(
        row.get("role") == "tool"
        and row.get("tool_call_id") in turns_by_call_id
        and row.get("content") != turns_by_call_id[row["tool_call_id"]]
        for row in prefix
    ):
        return False
    return all(
        compressor._is_context_summary_message(row)
        or (compressor._is_real_user_turn(row) and not is_user_role_scaffolding(row))
        for row in prefix if row.get("role") == "user"
    )


def _is_complete_summary(reply: Any, text: str) -> bool:
    """A finished reply in the requested ``##`` structure: not cut off, refused, or a preamble to a tool call."""
    return reply.finish_reason == "stop" and not reply.tool_calls and _SUMMARY_HEADING.search(text) is not None


@dataclass(frozen=True)
class WarmFork:
    """An admitted fork: the chat's request inputs, frozen on the turn's thread."""

    capture: Any  # side_question_request.SideQuestionCapture
    cancel_event: threading.Event
    turns_pointer: str = WARM_FORK_TURNS_POINTER

    def request_messages(self, query: str) -> list[dict[str, Any]]:
        return [*self.capture.messages, {"role": "user", "content": query}]

    def ask(self, query: str) -> Optional[str]:
        """The summary text, or None for the standard call to run. A cancelled pass ends the request; the standard
        call then sends nothing either (``aux_interrupt_protection`` carries the same event)."""
        from agent.auxiliary_client import _effective_aux_timeout
        from agent.side_question_request import ask_text_only

        return ask_text_only(
            self.capture, query, timeout=_effective_aux_timeout("compression", None), task="compression",
            skip_cache_write=True, cancel_event=self.cancel_event, accept=_is_complete_summary,
        )

    def run_for_summary(
        self, compressor: Any, turns: list[dict[str, Any]], summary_budget: int,
        focus_topic: Optional[str], memory_context: str, has_user_turn: bool, prompt_started_at: float,
    ) -> Optional[str]:
        """Ask the fork using the standard summary prompt and record aux telemetry; None on miss."""
        language_anchor = compressor._summary_language_anchor(turns)
        instructions, source = compressor._build_summary_prompt(
            self.turns_pointer, summary_budget, focus_topic, memory_context, has_user_turn,
        )
        query = f"{instructions['content']}\n\n{source['content']}{language_anchor}"
        started = compressor._summary_monotonic()
        content = self.ask(query)
        if content:
            compressor._last_aux_resolved_model = compressor.model or None
            compressor._record_aux_compression_call(
                prompt_messages=self.request_messages(query), max_tokens=None,
                duration_ms=int((compressor._summary_monotonic() - started) * 1000),
                aux_provider=compressor.provider, aux_model=compressor.model,
                effective_aux_context=compressor.context_length,
                phase_timings={"prompt_build_ms": max(0, int((started - prompt_started_at) * 1000))},
            )
        return content


def plan_warm_fork(
    agent: Any, compressor: Any, prefix: list[dict[str, Any]], turns: list[dict[str, Any]],
    cancel_event: threading.Event, *, now: Optional[float] = None,
) -> Optional[WarmFork]:
    """The fork to ask for a summary of *turns*, the summarizer's view of the window *prefix* ends with, or None.
    Turn thread only: the capture binds the turn's prompt, tools and profile."""
    if not (
        _cache_serves_prefix(agent, time.time() if now is None else now)
        and _compression_follows_chat(agent, compressor)
        and _replays_as_summarized(compressor, prefix, turns)
    ):
        return None
    from agent.side_question_request import capture_turn

    return WarmFork(capture_turn(agent, prefix, f"compaction-prepare-{time.monotonic_ns()}"), cancel_event)
