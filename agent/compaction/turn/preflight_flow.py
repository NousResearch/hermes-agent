"""Per-turn compaction flow: the convergence guard, turn-start compaction, the pre-API gate and post-tool compression.

One module that no release or canary shipped, so a process that outlived ``hermes update`` and still
holds older compaction modules never gets a stale copy of it through an old path's shim. Importing it
loads only the standard library: every first-party dependency is imported inside the function that
uses it, so ``import agent.compaction.turn`` stays light and an old process's cached modules are only
consulted when a function runs. Nothing here imports ``agent.conversation_loop`` at module level
(cycle). Predicates and estimators that tests patch on ``agent.turn_context`` are read through that
module at call time so patches intercept.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import re
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Optional

if TYPE_CHECKING:
    from agent.compaction.decision import CompactionDecision

_turn_context_logger = logging.getLogger("agent.turn_context")
logger = logging.getLogger("agent.conversation_loop")


# In-turn convergence guard: stop elective summaries that only buy re-reads (#163542).
#
# A turn that needs several large tool outputs visible at once (six ~8K-token files in a 64K window)
# cannot fit them under the elective threshold. Each summary drops some, the model reads them again,
# and that refill triggers the next summary: a livelock that never answers. Headroom checks miss it
# because every summary clears plenty of room.
#
# The progress test is the tool output itself. Every normalized line of tool output seen this turn is
# fingerprinted: exact re-reads and re-reads with slightly different arguments return the same lines,
# and the few lines that do differ (offset hints, repeat-read notes) stay under the novelty share.
# An elective compaction after a cycle whose tool output was almost all already-seen content is a
# strike; a cycle with genuinely new output resets the count, so long turns making progress are never
# paused. ``PAUSE_STRIKES`` consecutive strikes pause elective compaction for the rest of THIS turn,
# letting the working set fill the remaining window, but only while the request plus its output
# reserve still fits the model window: past that, elective compaction runs as before, so a provider
# that clips instead of rejecting never answers from a truncated prompt. Provider-proven overflow
# recovery and manual /compress never consult this guard, and every user turn builds a fresh one with
# its loop state.


# Consecutive non-progress elective compactions that pause elective compaction for the turn.
PAUSE_STRIKES = 2
# A cycle is progress when its unseen tool output reaches this many characters...
NOVEL_MIN_CHARS = 64
# ...and this share of all tool output the cycle produced (varied-argument hints stay below it).
NOVEL_MIN_FRACTION = 0.05
# Lines shorter than this (braces, blank-ish rows) carry no identity.
MIN_LINE_CHARS = 8
# Bounded fingerprint memory. Forgetting the oldest entries can only make old content look new,
# which errs toward "progress" (never a false pause).
MAX_FINGERPRINTS = 32_768

PAUSE_WARNING = (
    "⚠ Automatic summaries keep dropping content that this turn then re-reads ({strikes} in a row with no new "
    "tool output). Pausing automatic summaries for the rest of this turn so the working set can fit; "
    "overflow recovery and /compress still work."
)

_JSON = json.JSONDecoder()
_VOLATILE_JSON_KEYS = frozenset({"screenshot_path"})
# Path tokens end at whitespace or quotes. Scanning token by token keeps masking linear: a single
# backtracking pattern over a long unspaced (CJK) summary was cubic.
_PATH_TOKEN_SEPARATORS_RE = re.compile(r"([\s\"']+)")
_SCREENSHOT_WORD_RE = re.compile("screenshot", re.IGNORECASE)
_PNG_SUFFIX_RE = re.compile(r"\.png", re.IGNORECASE)
_BYTE_IDENTICAL_NOTE_PREFIX = "[hermes note: this result is byte-identical"


def _mask_screenshot_token(token: str) -> str:
    word = _SCREENSHOT_WORD_RE.search(token)
    if word is None:
        return token
    end = -1
    for png in _PNG_SUFFIX_RE.finditer(token, word.end()):
        end = png.end()
    return token if end < 0 else "<screenshot>" + token[end:]


def _mask_screenshot_paths(text: str) -> str:
    """Replace each path token naming a ``*screenshot*.png`` with ``<screenshot>`` (the generated
    path identifies the capture, not its content)."""
    if _SCREENSHOT_WORD_RE.search(text) is None:
        return text
    return "".join(
        part if index % 2 else _mask_screenshot_token(part)
        for index, part in enumerate(_PATH_TOKEN_SEPARATORS_RE.split(text))
    )


def _string_leaves(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in _VOLATILE_JSON_KEYS:
                continue
            if isinstance(item, str):
                cleaned = _mask_screenshot_paths(item) if key == "summary" else item
                yield f"{key}: {cleaned}" if len(cleaned) < MIN_LINE_CHARS else cleaned
            elif isinstance(item, (int, float, bool)):
                yield f"{key}: {item}"
            else:
                yield from _string_leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _string_leaves(item)


def _strip_envelopes(text: str) -> str:
    if text.startswith('<untrusted_tool_result source="'):
        _, separator, payload = text.partition("\n\n")
        if separator:
            text = payload.removesuffix("\n</untrusted_tool_result>")
    if text.startswith("<persisted-output>\n"):
        # The archive path identifies the call, not the output.
        header, marker, rest = text.partition("\nFull output saved to: ")
        if marker:
            text = header + "\n" + rest.partition("\n")[2]
    return text


def _image_part_identity(part: dict[str, Any]) -> str:
    img = part.get("image_url")
    url = img.get("url") if isinstance(img, dict) else img
    if isinstance(url, str) and url:
        digest = hashlib.blake2b(url.encode("utf-8", "replace"), digest_size=12).hexdigest()
        return f"image_url:{digest}"
    return ""


def _tool_text(content: Any) -> Iterable[str]:
    """The text a tool row carries: unwrap transport envelopes, ignore repeat-read/guardrail
    refusal stubs, decode leading JSON, and preserve image part identities."""
    if isinstance(content, list):  # multimodal parts
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "image_url":
                ident = _image_part_identity(part)
                if ident:
                    yield ident
            else:
                yield from _tool_text(str(part.get("text") or ""))
        return
    text = _strip_envelopes(content if isinstance(content, str) else "")
    if text.lstrip().lower().startswith(_BYTE_IDENTICAL_NOTE_PREFIX):
        return
    if text[:1] in ("{", "["):
        try:
            value, end = _JSON.raw_decode(text)
        except ValueError:
            pass
        else:
            if isinstance(value, dict) and (
                value.get("guardrail_refusal") is True
                or (value.get("dedup") is True and value.get("content_returned") is False)
            ):
                return
            yield from _string_leaves(value)
            text = text[end:]
    if not text.lstrip().lower().startswith(_BYTE_IDENTICAL_NOTE_PREFIX):
        yield text


def _normalized_lines(content: Any) -> Iterable[str]:
    for text in _tool_text(content):
        for raw in text.splitlines():
            line = " ".join(raw.split())
            if len(line) >= MIN_LINE_CHARS:
                yield line


class TurnCompactionGuard:
    """Per-turn decision owner for elective compaction convergence (lives on the loop state)."""

    def __init__(self) -> None:
        self._seen: dict[int, None] = {}
        self._novel_chars = 0
        self._total_chars = 0
        self.strikes = 0
        self.paused = False

    def observe_tool_rows(self, rows: Iterable[Any]) -> None:
        """Fingerprint the tool results one round appended (deduping within each row)."""
        for row in rows:
            if isinstance(row, dict) and row.get("role") == "tool":
                seen_in_row: set[int] = set()
                for line in _normalized_lines(row.get("content")):
                    self._observe_line(line, seen_in_row)

    def _observe_line(self, line: str, seen_in_row: set[int]) -> None:
        key = int.from_bytes(hashlib.blake2b(line.encode("utf-8", "replace"), digest_size=8).digest(), "big")
        if key in seen_in_row:
            return
        seen_in_row.add(key)
        self._total_chars += len(line)
        if key in self._seen:
            return
        self._novel_chars += len(line)
        self._seen[key] = None
        if len(self._seen) > MAX_FINGERPRINTS:
            del self._seen[next(iter(self._seen))]

    def admits_skip(self, agent: Any, request_tokens: Any) -> bool:
        """Whether this request may be sent without the elective compaction it would otherwise get:
        only while paused AND the request plus its output reserve fits the model window."""
        from agent.compaction.persistence.locks import request_fits_with_output_reserve
        return self.paused and request_fits_with_output_reserve(agent, request_tokens)

    def note_compaction(self, agent: Any, *, elective: bool, committed: bool = True) -> None:
        """Score the cycle a committed elective compaction ends; pause (and warn once) on the K-th
        strike. Uncommitted/aborted calls, cycles with negligible tool output, and provider-proven
        overflow recoveries are not scored as re-read strikes."""
        if not elective or not committed:
            return
        if self._total_chars < NOVEL_MIN_CHARS:
            self._novel_chars = self._total_chars = 0
            return
        progressed = (
            self._novel_chars >= NOVEL_MIN_CHARS
            and self._novel_chars >= self._total_chars * NOVEL_MIN_FRACTION
        )
        self._novel_chars = self._total_chars = 0
        self.strikes = 0 if progressed else self.strikes + 1
        if self.strikes >= PAUSE_STRIKES and not self.paused:
            self.paused = True
            agent._emit_warning(PAUSE_WARNING.format(strikes=self.strikes))


# Turn-start compaction for ``build_turn_context``, plus the small compression-attempt helpers the
# pre-API / post-tool sites below share. Three passes, in order: idle-triggered compaction (opt-in,
# wall-clock gap), preflight context compression (token threshold), and the uncompressed-session
# overflow-warning re-arm. ``run_turn_start_compaction`` mutates ``agent`` exactly as the inline
# prologue did and returns a ``CompactionOutcome``.


@dataclass
class CompactionOutcome:
    """Locals rebuilt by turn-start compaction (``build_turn_context`` reads them back)."""

    messages: list[dict[str, Any]]
    active_system_prompt: Optional[str]
    conversation_history: Optional[list[dict[str, Any]]]
    current_turn_user_idx: int
    # A preflight pass (threshold or engine-driven) actually rebuilt ``messages``.
    compressed: bool = False
    # Preflight proved an immediate retry ineffective (no progress / insufficient).
    blocked: bool = False


# ── Helpers shared by every compression-attempt site ──


def _clear_overflow_warn(agent: Any) -> None:
    """Re-arm the context-overflow warning dedup (test doubles may lack the method)."""
    # Compression is actually running (block cleared / was never blocked) — reset the blocked-overflow
    # warning dedup so a future blocked-over-threshold turn can warn again (silent-overflow fix #62625).
    # A host without the notice hooks (a test double built via object.__new__) has nothing to re-arm.
    _clear_warn = getattr(agent, "_clear_context_overflow_warn", None)
    if callable(_clear_warn):
        _clear_warn()


def _reset_retry_state_after_compaction(agent: Any) -> None:
    """Give the compacted request a fresh chance: clear retry/empty-response state."""
    agent._empty_content_retries = 0
    agent._thinking_prefill_retries = 0
    agent._last_content_with_tools = None
    agent._last_content_tools_all_housekeeping = False
    agent._mute_post_response = False


def _awaiting_real_usage(compressor: Any) -> bool:
    """A fresh compaction or native checkpoint must reach the provider before a local estimate counts
    (``ContextEngine.awaiting_real_usage_after_compression``). The one read of it in this module: engines
    outside the contract (duck-typed hosts) may still publish it."""
    return bool(getattr(compressor, "awaiting_real_usage_after_compression", False))


def _active_cooldown(compressor: Any) -> Any:
    """The engine's active summary-failure cooldown record, or None. The one read of it in this module: the
    capability is optional (``CooldownEngine``), and an engine that publishes only this method keeps it."""
    return getattr(compressor, "get_active_compression_failure_cooldown", lambda: None)()


def _defers_to_real_usage(agent: Any, compressor: Any, tokens: int) -> bool:
    """A whole-context rough estimate the provider's next real count must confirm. A usage-anchored figure
    (real usage + the delta appended since) never defers; the anchor flag is stamped per request by the
    request assembly."""
    if vars(agent).get("_request_pressure_anchored") is True:
        return False
    return bool(getattr(compressor, "should_defer_preflight_to_real_usage", lambda _tokens: False)(tokens))


def _request_verdict(
    agent: Any, compressor: Any, tokens: int, *, overflow: bool = False, facts: Any = None,
) -> tuple[Any, Any]:
    """``(verdict, engine admission)`` for one request: the agent's ``CompactionSession.before_request``,
    handed the engine's lazily-taken latch reading (``EngineAdmission``) and the host facts. The one place
    every automatic site in this module decides whether to compact."""
    from agent.compaction.guard import Trigger
    from agent.compaction.turn.admission import EngineAdmission, decision_session, request_verdict

    admission = EngineAdmission(compressor, tokens, overflow=overflow)
    # ``CompactionSession.before_request``, through the leaf that implements it (rolling-update safe).
    verdict = request_verdict(
        decision_session(agent), tokens, now_monotonic=time.monotonic(), now_wall=time.time(),
        trigger=Trigger.OVERFLOW if overflow else Trigger.PRE_API, admission=admission, facts=facts,
    )
    return verdict, admission


def _apply_grown_window(agent: Any, compressor: Any, grown: int) -> None:
    """A managed local runtime granted a bigger window: recalibrate the compressor."""
    compressor.update_model(
        agent.model, grown, base_url=agent.base_url or "", api_key=agent.api_key or "",
        provider=agent.provider or "", api_mode=agent.api_mode or "",
    )
    agent._buffer_status(
        f"📈 Context window grown to {grown // 1024}K "
        f"(local model; conversation continues uncompressed)"
    )


def _refund_api_call(agent: Any, api_call_count: int) -> int:
    """Refund the call count and iteration budget for a pass that should not consume it:
    one that never reached the provider (preflight) or a provider-switch fallback hop."""
    # Host progress-aware timeout (#98722, salvaged from #98741): this preflight iteration never reached the
    # provider. Refund its provisional call/budget exactly like a successful pre-API compaction, then stop
    # before the unchanged oversized request reaches the provider — its overflow error would only invoke
    # compression again on the same transcript with the wait budget already spent.
    api_call_count -= 1
    agent._api_call_count = api_call_count
    agent.iteration_budget.refund()
    return api_call_count


def _reanchor(agent: Any, messages: list[Any], user_message: Any) -> int:
    """Compaction rebuilt ``messages``: re-anchor this turn's user index so the
    api_content stamp, injection site and persist-override row hit the same dict."""
    from agent.turn_context import reanchor_current_turn_user_idx

    # The staged uid is immutable: a projection without it (a context engine that rebuilt the rows) leaves the
    # turn unproven (-1), so no override lands; build_api_messages still sends the turn's context on the wire.
    idx = reanchor_current_turn_user_idx(messages, user_message, agent._current_turn_message_uid)
    agent._persist_user_message_idx = idx
    return idx


# ── Turn-start passes ──


def run_turn_start_compaction(
    agent: Any, *, messages: list[dict[str, Any]], system_message: Optional[str],
    active_system_prompt: Optional[str], conversation_history: Optional[list[dict[str, Any]]],
    current_turn_user_idx: int, user_message: Any, effective_task_id: str, plugin_user_context: str = "",
) -> CompactionOutcome:
    """Idle compaction, preflight compression (or the uncompressed guard), then the cold-cache prune.
    ``plugin_user_context``: this turn's ``pre_llm_call`` context, which the next request adds."""
    out = CompactionOutcome(
        messages=messages, active_system_prompt=active_system_prompt,
        conversation_history=conversation_history, current_turn_user_idx=current_turn_user_idx,
    )
    # A Stop during the idle pass skips preflight; the loop's first iteration ends the turn interrupted.
    if _idle_compaction(agent, out, system_message, user_message, effective_task_id):
        return out
    _preflight_compression(agent, out, system_message, user_message, effective_task_id, plugin_user_context)
    from agent.compaction.stubs import turn_start_cold_prune

    turn_start_cold_prune(agent, out, effective_task_id)
    return out


def idle_reference_timestamp(messages: list[Any], current_turn_user_idx: Optional[int]) -> Optional[float]:
    """Newest ``timestamp`` among the transcript rows that precede this turn's user message.

    This is the idle reference for idle compaction (#79357). The in-memory ``_last_activity_ts``
    cannot serve: every turn entry re-stamps it before the idle check runs (the durable turn
    lease's ``start()``, the gateway's cached-agent reset), and a rebuilt agent (cache eviction,
    restart) starts with it set to construction time — so the measured gap was always ~0. The
    transcript's own timestamps survive all three. Returns ``None`` when no prior row carries a
    usable timestamp, so the caller can fall back to the in-memory clock.
    """
    end = current_turn_user_idx if isinstance(current_turn_user_idx, int) and current_turn_user_idx >= 0 else len(messages)
    newest: Optional[float] = None
    for msg in messages[:end]:
        if not isinstance(msg, dict):
            continue
        ts = msg.get("timestamp")
        if isinstance(ts, bool) or not isinstance(ts, (int, float)) or ts <= 0:
            continue
        if newest is None or ts > newest:
            newest = float(ts)
    return newest


@dataclass(frozen=True)
class IdleAdmission:
    """What the idle gates measured when they admitted a compaction."""

    tokens: int
    floor_tokens: int
    last_compaction_tokens: int


def idle_compaction_admission(
    agent: Any, messages: list[Any], system_prompt: str, idle_gap: float,
) -> Optional[IdleAdmission]:
    """The idle gates (``_should_idle_compact``) for *messages* after *idle_gap* seconds, shared by the
    turn-start trigger and the gateway's background run: None when they refuse."""
    from agent import turn_context as _tc
    from agent.compaction.turn.admission import compaction_config

    _compressor = agent.context_compressor
    # A live or restored native checkpoint must reach its issuer once so real usage,
    # rather than an opaque ciphertext estimate, decides whether local compression is
    # still needed.  Threshold and post-tool preflight honor the same latch.
    if _awaiting_real_usage(_compressor):
        return None
    # Route-aware pressure: on compacted native-Codex sessions the durable figure
    # overstates the wire, so reuse the preflight estimator.
    tokens = _tc._preflight_request_tokens(agent, messages, system_prompt)
    # Don't summarise a thread already below the post-compression target size (0 for an engine
    # without the built-in compressor's ratio).
    from agent.compaction.route_plan import summary_floor_tokens
    floor = summary_floor_tokens(_compressor)
    cooldown = _active_cooldown(_compressor)
    # What the previous pass actually produced — the honest floor versus the theoretical
    # ``floor``. Type pin: compressor doubles expose truthy non-ints here; only a real
    # int may raise the floor, anything else falls back to 0 (original semantics).
    last = getattr(_compressor, "last_compression_rough_tokens", 0)
    if not isinstance(last, int) or isinstance(last, bool):
        last = 0
    if not _tc._should_idle_compact(
        enabled=agent.compression_enabled,
        idle_after_seconds=compaction_config(agent).compression_idle_compact_after_seconds,
        idle_gap_seconds=idle_gap, tokens=tokens, floor_tokens=floor,
        cooldown_active=bool(cooldown), last_compaction_tokens=last,
    ):
        return None
    return IdleAdmission(tokens=tokens, floor_tokens=floor, last_compaction_tokens=last)


def _idle_compaction(
    agent: Any, out: CompactionOutcome, system_message: Optional[str], user_message: Any,
    effective_task_id: str,
) -> bool:
    """Idle-triggered compaction (opt-in; ``idle_compact_after_seconds``): fires on the
    wall-clock gap since the newest pre-turn transcript row (``idle_reference_timestamp``;
    ``_last_activity_ts`` only as a fallback); a cheap gap check gates the estimate.
    Returns True when a compaction pass ran and an interrupt is pending after it."""
    from agent.context_engine import automatic_compaction_status_message
    from agent.compaction.conversation_compression import IDLE_COMPACTION_STATUS_TEMPLATE
    from agent.compaction.transcript_anchors import conversation_history_after_compression
    from agent.turn_interrupt_exit import is_interrupt_requested
    messages = out.messages
    from agent.compaction.turn.admission import compaction_config

    _idle_after = compaction_config(agent).compression_idle_compact_after_seconds
    if not (agent.compression_enabled and _idle_after > 0 and messages):
        return False
    _now = time.time()
    _idle_ref = idle_reference_timestamp(messages, out.current_turn_user_idx)
    if _idle_ref is None:
        # Stamped by the activity tracker once the agent did anything; a fresh agent has no stamp yet.
        _idle_ref = vars(agent).get("_last_activity_ts", _now)
    _idle_gap = _now - _idle_ref
    if _idle_gap < _idle_after:
        return False
    admitted = idle_compaction_admission(agent, messages, out.active_system_prompt or "", _idle_gap)
    if admitted is None:
        return False
    from agent.turn_context import save_input_before_compaction
    if not save_input_before_compaction(agent, messages, out.conversation_history):
        return False
    _compressor = agent.context_compressor
    _idle_tokens = admitted.tokens
    _turn_context_logger.info(
        "Idle compaction: %ss idle >= %ss, ~%s tokens > %s floor (last compaction produced ~%s) (session %s)",
        int(_idle_gap), _idle_after, f"{_idle_tokens:,}", f"{admitted.floor_tokens:,}",
        f"{admitted.last_compaction_tokens:,}" if admitted.last_compaction_tokens > 0 else "n/a",
        agent.session_id or "none",
    )
    _idle_status = automatic_compaction_status_message(
        _compressor,
        phase="idle",
        default_message=IDLE_COMPACTION_STATUS_TEMPLATE.format(
            idle_seconds=int(_idle_gap), tokens=_idle_tokens
        ),
        approx_tokens=_idle_tokens,
        idle_seconds=int(_idle_gap),
        model=agent.model,
    )
    if _idle_status:
        agent._emit_status(_idle_status)
    out.messages, out.active_system_prompt = agent._compress_context(
        messages, system_message, approx_tokens=_idle_tokens, task_id=effective_task_id, trigger="idle",
    )
    # ``_compress_context`` returns the INPUT list object when it skips; only
    # re-baseline and re-anchor after a real compaction.
    if out.messages is not messages:
        out.conversation_history = conversation_history_after_compression(
            agent, out.messages, out.conversation_history
        )
        out.current_turn_user_idx = _reanchor(agent, out.messages, user_message)
    return is_interrupt_requested(agent)


def _codex_native_auto_compaction(agent: Any) -> bool:
    """Codex app-server threads are compacted by the codex agent itself; Hermes only
    initiates compaction in "hermes" mode."""
    from agent.compaction.route_plan import codex_app_server_owns_compaction

    from agent.compaction.turn.admission import compaction_config

    return codex_app_server_owns_compaction(agent.api_mode, compaction_config(agent).codex_app_server_auto_compaction)


def _delegated_runtime_skips_auto_compaction(agent: Any) -> bool:
    """True when the active delegated runtime owns its own compaction so Hermes must not
    initiate preflight auto-compaction."""
    from agent.delegated_runtime import delegated_runtime_for_agent

    spec = delegated_runtime_for_agent(agent)
    if spec is None:
        return False
    if spec.api_mode == "codex_app_server":
        return _codex_native_auto_compaction(agent)
    return not spec.supports_hermes_compaction


def _log_delegated_preflight_skip(agent: Any) -> None:
    """Log why Hermes skipped preflight auto-compaction for a delegated runtime."""
    delegated_mode = getattr(agent, "api_mode", None)
    if delegated_mode == "codex_app_server":
        _turn_context_logger.info(
            "Skipping Hermes preflight compression for codex app-server "
            "(mode=%s); Hermes will not start thread compaction here.",
            getattr(agent, "codex_app_server_auto_compaction", "native"),
        )
        return
    _turn_context_logger.info(
        "Skipping Hermes preflight compression for delegated runtime %s; "
        "Hermes will not start thread compaction here.",
        delegated_mode,
    )


def _preflight_compression(
    agent: Any, out: CompactionOutcome, system_message: Optional[str], user_message: Any,
    effective_task_id: str, plugin_user_context: str = "",
) -> None:
    """Preflight context compression; the cheap pre-check gates the full estimate
    (see ``_should_run_preflight_estimate`` for the OR semantics). The trigger, the protected rows
    and whether Hermes compacts this route at all come from the route plan."""
    from agent import turn_context as _tc
    from agent.compaction.route_plan import route_plan_for_agent

    agent._turn_received_provider_response = False
    agent._turn_preflight_display_snapshot = None
    if not agent.compression_enabled:
        _rearm_uncompressed_overflow_warn(agent, out.messages, out.active_system_prompt)
        return
    _compressor = agent.context_compressor
    # A structural no-op ("nothing eligible among N messages") is a verdict about that transcript;
    # the gateway daemon keeps this compressor across turns, so a grown transcript re-arms it.
    from agent.compaction.turn.admission import (
        DEFER_TO_REAL_USAGE, HOST_OWNS_COMPACTION, RequestFacts, compaction_config, is_latch_block,
    )

    # Optional engine hooks, each checked on its own (a custom engine may publish one without the rest).
    _lift = getattr(_compressor, "lift_structural_backoff_if_grown", None)
    if callable(_lift):
        _lift(len(out.messages))
    plan = route_plan_for_agent(agent, compressor=_compressor)
    if _tc._review_fork_first_request_pending(agent) or not _tc._should_run_preflight_estimate(
        out.messages, plan.protect_first_n, plan.protect_last_n, plan.threshold_tokens,
    ):
        return

    _preflight_tokens = _tc._preflight_request_tokens(
        agent, out.messages, out.active_system_prompt or ""
    )
    # Compressor doubles and plugin engines may lack the display hooks: no snapshot, and the
    # finalizer's rollback stays disarmed.
    _snapshot_fn = getattr(_compressor, "snapshot_preflight_display_tokens", None)
    if callable(_snapshot_fn):
        _snapshot_val = _snapshot_fn()
        # Type pin: MagicMock compressors return truthy Mock objects — only a real int
        # snapshot may arm the interrupted-turn rollback.
        if isinstance(_snapshot_val, int) and not isinstance(_snapshot_val, bool):
            agent._turn_preflight_display_snapshot = _snapshot_val
    _preflight_deferred = _defers_to_real_usage(agent, _compressor, _preflight_tokens)
    _codex_native_auto = plan.strategy == "native_codex" or _delegated_runtime_skips_auto_compaction(agent)

    _maybe_seed = getattr(_compressor, "maybe_seed_preflight_display_tokens", None)
    if not _preflight_deferred and callable(_maybe_seed):
        # Display-only seed: a real provider reading wins and the -1 sentinel stays
        # protected. Also feeds the tool-loop gate on usage-less responses.
        _maybe_seed(_preflight_tokens)

    _compression_cooldown = _active_cooldown(_compressor)
    _facts = RequestFacts(
        cooldown=_cooldown_block_reason(_compression_cooldown), defer_to_real_usage=_preflight_deferred,
        host_owns_compaction=_codex_native_auto,
    )
    _verdict, _ = _request_verdict(agent, _compressor, _preflight_tokens, facts=_facts)
    _should_compress_now = _verdict.allow
    _compress_block_reason = _verdict.reason if is_latch_block(_verdict) else None
    if _compress_block_reason == _facts.cooldown and _preflight_tokens < plan.threshold_tokens:
        _compress_block_reason = None  # a cooldown under the threshold blocks nothing worth a warning
    if _verdict.reason == DEFER_TO_REAL_USAGE:
        _turn_context_logger.info(
            "Skipping preflight compression: rough estimate ~%s >= %s is not anchored on "
            "real usage (last real provider prompt %s); deferring to the next response",
            f"{_preflight_tokens:,}", f"{plan.threshold_tokens:,}",
            f"{_compressor.last_real_prompt_tokens:,}",
        )
    elif _compression_cooldown and _verdict.reason == _facts.cooldown:
        _turn_context_logger.info(
            "Skipping preflight compression: same-session cooldown active "
            "(~%s seconds remaining, session %s)",
            int(_compression_cooldown.get("remaining_seconds", 0.0)),
            agent.session_id or "none",
        )
    elif _verdict.reason == HOST_OWNS_COMPACTION:
        if _delegated_runtime_skips_auto_compaction(agent):
            _log_delegated_preflight_skip(agent)
        else:
            _turn_context_logger.info(
                "Skipping Hermes preflight compression for codex app-server "
                "(mode=%s); Hermes will not start thread compaction here.",
                compaction_config(agent).codex_app_server_auto_compaction,
            )
    if _should_compress_now:
        # Managed local runtime: growing the window beats compressing (ladder order;
        # same seam as _maybe_grow_local_window in the loop).
        try:
            from agent.conversation_loop import _maybe_grow_local_window

            _grown = _maybe_grow_local_window(agent, _compressor, _preflight_tokens)
        except Exception:
            _grown = None
        if _grown:
            _apply_grown_window(agent, _compressor, _grown)
            plan = route_plan_for_agent(agent, compressor=_compressor)  # the grown window re-resolves the route
            _should_compress_now = _request_verdict(agent, _compressor, _preflight_tokens, facts=_facts)[0].allow
    if _should_compress_now:
        _run_preflight_passes(
            agent, out, _compressor, _preflight_tokens, system_message, effective_task_id,
            plugin_user_context=plugin_user_context,
        )
    elif _compress_block_reason:
        # Over threshold but compression blocked: surface a deduped warning so the
        # user can /new or /compress instead of a silent provider limit.
        agent._warn_context_overflow_blocked(_compress_block_reason, _preflight_tokens, plan.threshold_tokens)
    else:
        # Sub-threshold and unblocked — re-arm the overflow warning.
        _clear_overflow_warn(agent)
        # Engine maintenance only when NO skip-branch fired: cooldown, deferred
        # estimate, or codex-native route keep the engine hook unconsulted.
        if not (_compression_cooldown or _preflight_deferred or _codex_native_auto):
            _engine_preflight_maintenance(
                agent, out, _compressor, _preflight_tokens, system_message, effective_task_id
            )

    if out.compressed:
        # Compression rebuilt the list, so the pre-compression user index is stale.
        # Exact-content match first so a todo-snapshot can't steal it.
        out.current_turn_user_idx = _reanchor(agent, out.messages, user_message)


def _run_preflight_passes(
    agent: Any, out: CompactionOutcome, _compressor: Any, _preflight_tokens: int,
    system_message: Optional[str], effective_task_id: str, *, plugin_user_context: str = "",
) -> None:
    """Threshold-triggered preflight passes (honor ``compression.max_attempts`` like
    the loop's sites, default 3), after the recoverable projection when it alone fits."""
    from agent.compaction.modes.prepared import defer_for_running_prepared
    from agent.context_engine import automatic_compaction_status_message
    from agent.compaction.conversation_compression import (
        compression_skipped_due_to_lock, PREFLIGHT_COMPRESSION_STATUS_TEMPLATE,
    )
    from agent.compaction.transcript_anchors import conversation_history_after_compression
    from agent.turn_interrupt_exit import is_interrupt_requested
    from agent import turn_context as _tc

    if defer_for_running_prepared(
        agent, out.messages, _preflight_tokens, active_system_prompt=out.active_system_prompt,
    ):
        _turn_context_logger.info(
            "Preflight compression deferred: matching prepared pass still running and request fits "
            "(~%s tokens, ctx %s, session %s)",
            f"{_preflight_tokens:,}", f"{_compressor.context_length:,}", agent.session_id or "none",
        )
        return
    agent._deferred_prepared_pass = None

    if not _tc.save_input_before_compaction(agent, out.messages, out.conversation_history):
        return  # a deferral, like a held compression lock: later passes this turn stay available
    if _project_before_summary(agent, out, _compressor, _preflight_tokens, effective_task_id, plugin_user_context):
        _clear_overflow_warn(agent)
        return
    out.compressed = True
    # Compression is actually running — reset the dedup so a future blocked turn can
    # warn again.
    _clear_overflow_warn(agent)
    _turn_context_logger.info(
        "Preflight compression: ~%s tokens >= %s threshold (model %s, ctx %s)",
        f"{_preflight_tokens:,}", f"{_compressor.threshold_tokens:,}", agent.model,
        f"{_compressor.context_length:,}",
    )
    _preflight_status = automatic_compaction_status_message(
        _compressor,
        phase="preflight",
        default_message=PREFLIGHT_COMPRESSION_STATUS_TEMPLATE.format(
            tokens=_preflight_tokens, threshold=_compressor.threshold_tokens
        ),
        approx_tokens=_preflight_tokens,
        threshold_tokens=_compressor.threshold_tokens,
        context_length=_compressor.context_length,
        model=agent.model,
    )
    if _preflight_status:
        agent._emit_status(_preflight_status)
    from agent.compaction.turn.admission import compaction_config

    _max_preflight_passes = compaction_config(agent).max_compression_attempts
    for _pass in range(_max_preflight_passes):
        _preflight_input = out.messages
        _orig_len = len(_preflight_input)
        _orig_tokens = _preflight_tokens
        out.messages, out.active_system_prompt = agent._compress_context(
            _preflight_input, system_message, approx_tokens=_preflight_tokens,
            task_id=effective_task_id, trigger="turn_start_threshold",
        )
        if is_interrupt_requested(agent):
            # A pass that Stop cut short proves nothing; never fail closed on it.
            out.conversation_history = conversation_history_after_compression(
                agent, out.messages, out.conversation_history
            )
            break
        if out.messages is _preflight_input and compression_skipped_due_to_lock(agent):
            # Lock-skip: another path holds the lock, so this is a DEFER, not proof of
            # incompressibility — don't arm the blocker; stop passes this turn.
            _turn_context_logger.info(
                # That is a temporary DEFER, not proof the transcript cannot compress — do NOT arm the
                # insufficient-progress blocker (the loop's error handlers must keep their provider-proven
                # retry budget) and stop preflight passes for this turn; the lock winner is shrinking the
                # same session concurrently. See #69870.
                "Preflight compression deferred: compression lock "
                "held by another path (session %s)",
                agent.session_id or "none",
            )
            break
        # Re-estimate so size-only compression (same rows, fewer tokens) counts as
        # progress.
        _preflight_tokens = _tc._preflight_request_tokens(
            agent, out.messages, out.active_system_prompt or ""
        )
        if not _tc.compression_made_progress(
            _orig_len, len(out.messages), _orig_tokens, _preflight_tokens
        ):
            _tc._fail_closed_after_preflight_timeout(agent, _preflight_tokens)
            _tc._fail_closed_on_insufficient_progress(agent, _preflight_tokens)
            out.blocked = True
            break  # Cannot compress further: neither rows nor tokens moved
        out.conversation_history = conversation_history_after_compression(
            agent, out.messages, out.conversation_history
        )
        _reset_retry_state_after_compaction(agent)
        if not _request_verdict(agent, _compressor, _preflight_tokens)[0].allow:
            break
        if not _tc._compression_warrants_another_preflight_pass(
            _orig_tokens, _preflight_tokens, _compressor.threshold_tokens
        ):
            out.blocked = True
            _turn_context_logger.warning(
                "Preflight compression made insufficient progress: "
                "~%s -> ~%s request tokens; skipping additional passes",
                f"{_orig_tokens:,}", f"{_preflight_tokens:,}",
            )
            # Sub-5% progress on a request still above the window: no further pass will get under it.
            _tc._fail_closed_on_insufficient_progress(agent, _preflight_tokens)
            break


def _project_before_summary(
    agent: Any, out: CompactionOutcome, compressor: Any, preflight_tokens: int, effective_task_id: str,
    plugin_user_context: str,
) -> bool:
    """The pre-API/post-tool projection owner at turn start, after the input is saved: True when it committed
    (no summary this turn start; the loop's pre-API gate re-measures the assembled request). The turn-start
    reading predates this turn's ``pre_llm_call`` context (stamped after compaction), so it is added to the
    pressure handed over; an anchored reading already carries the provider gap and prefill/ephemeral. External
    memory prefetch also lands after compaction, at an unknown size: with a memory manager, summarize as before."""
    from agent.model_metadata import estimate_tokens_rough

    if _prune_hook(compressor, explicit_accept=True) is None or agent._memory_manager:
        return False
    projected = _project_instead_of_summary(
        agent, compressor, out.messages, out.active_system_prompt, out.current_turn_user_idx, effective_task_id,
        current_pressure_tokens=preflight_tokens + estimate_tokens_rough(plugin_user_context),
        request_context=plugin_user_context)
    if projected is out.messages:
        return False
    out.messages = projected
    return True


def _engine_preflight_maintenance(
    agent: Any, out: CompactionOutcome, _compressor: Any, _preflight_tokens: int,
    system_message: Optional[str], effective_task_id: str,
) -> None:
    """Engine-driven sub-threshold preflight maintenance: engines overriding
    ``should_compress_preflight()`` get exactly ONE ``compress()`` pass; a no-op never
    touches ``blocked``."""
    from agent.compaction.transcript_anchors import conversation_history_after_compression
    from agent.context_engine.contract import ContextEngine

    # An optional engine hook: duck-typed engines outside the contract may publish it too.
    _engine_preflight = getattr(_compressor, "should_compress_preflight", None)
    if not callable(_engine_preflight):
        return
    try:
        _wants_engine_preflight = bool(_engine_preflight(out.messages))
    except Exception as _preflight_exc:
        # A buggy engine must never break an otherwise-healthy turn.
        _turn_context_logger.debug(
            "should_compress_preflight raised %s; skipping "
            "engine-driven preflight maintenance",
            _preflight_exc,
        )
        return
    if not _wants_engine_preflight:
        return
    _turn_context_logger.info(
        "Engine-driven preflight maintenance: %s requested "
        "compress() at ~%s tokens (below %s threshold)",
        _compressor.name if isinstance(_compressor, ContextEngine) else type(_compressor).__name__,
        f"{_preflight_tokens:,}", f"{_compressor.threshold_tokens if isinstance(_compressor, ContextEngine) else 0:,}",
    )
    _engine_input = out.messages
    from agent.turn_context import save_input_before_compaction
    if not save_input_before_compaction(agent, _engine_input, out.conversation_history):
        return
    out.messages, out.active_system_prompt = agent._compress_context(
        _engine_input, system_message, approx_tokens=_preflight_tokens, task_id=effective_task_id,
        trigger="engine_preflight",
    )
    # ``_compress_context`` returns the INPUT list on every skip path and an engine
    # may no-op; re-baseline/re-anchor only after a REAL compaction.
    if out.messages is not _engine_input:
        out.compressed = True
        out.conversation_history = conversation_history_after_compression(
            agent, out.messages
        )
        _reset_retry_state_after_compaction(agent)


def _rearm_uncompressed_overflow_warn(
    agent: Any, messages: list[Any], active_system_prompt: Optional[str]
) -> None:
    """Uncompressed session guard: the warning fires from the loop's pre-API site;
    here we only RE-ARM the dedup once back under the window."""
    from agent import turn_context as _tc

    _ctx_len = getattr(agent.context_compressor, "context_length", None)
    if not (isinstance(_ctx_len, int) and _ctx_len > 0):
        return
    _raw_chars = 0
    for _m in messages:
        if not isinstance(_m, dict):
            continue
        _c = _m.get("content")
        if isinstance(_c, str):
            _raw_chars += len(_c)
        elif _c:
            # Non-string, non-empty (multimodal) content defeats a char count — force
            # the real estimate. None/"" contribute nothing.
            _raw_chars = _ctx_len + 1
            break
    # Cheap gate: raw text under ~1/4 of the window (4 chars/token) cannot be over it.
    if _raw_chars <= _ctx_len:
        _clear_overflow_warn(agent)
        return
    # Re-arm with the same route-aware (checkpoint-pruned wire) figure the warn site
    # measures, else a compacted session never clears the dedup and genuine overflow
    # warnings stay suppressed.
    _uncompressed_tokens = _tc._preflight_request_tokens(
        agent, messages, active_system_prompt or ""
    )
    if _uncompressed_tokens <= _ctx_len:
        _clear_overflow_warn(agent)


# Pre-API preflight compression and post-tool compression. Runs once per API call after the request
# pressure is measured: grow a managed llama.cpp window (last resort), or compress when over threshold
# (deferring on noisy estimates, in failure cooldown, or while the review fork's first request is
# pending), handle the provider-proven overflow re-check fail-closed, and emit the deduped
# blocked/uncompressed overflow warnings.


@dataclass
class PreflightGateVerdict:
    """``action``: ``"fallthrough"`` (make the API call), ``"continue"`` (window grown or
    history compacted — the call/budget was refunded, re-enter the turn loop and
    re-measure), ``"break"`` (turn ends: compression timeout or non-actionable compaction
    handoff — ``final_response``/``failed``/``_turn_exit_reason`` set) or ``"return"``
    (``result`` is the turn's result dict). The other fields are the loop locals the gate
    rebinds; ``_last_preflight_pressure`` is re-armed only by a compression pass."""

    action: str
    pending_moa_prepared_request: Any
    messages: Any
    active_system_prompt: Any
    conversation_history: Any
    api_call_count: Any
    compression_attempts: Any
    final_response: Any
    failed: Any
    _turn_exit_reason: Any
    _compression_timeout_exhausted: Any
    _preflight_compression_blocked: Any
    _provider_overflow_recovery_pending: Any
    _last_preflight_pressure: Any
    result: Optional[dict[str, Any]] = None


def _compaction_committed(agent: Any, result_messages: Any, input_messages: Any) -> bool:
    """True iff ``_compress_context`` committed a summary (not aborted/unchanged)."""
    try:
        status = agent._last_compression_outcome.status
    except AttributeError:
        status = None
    if isinstance(status, str):
        return status == "committed"
    return result_messages is not input_messages


def _relief_before_summary(
    agent: Any, v: PreflightGateVerdict, compressor: Any, request_pressure_tokens: int,
    provider_overflow_preflight: bool, turn_compaction_guard: Any, turn_start: Optional[int],
    effective_task_id: Any, grow_fn: Any,
) -> Optional[str]:
    """The one pre-summary admission decision, cheapest first: grow a managed local window
    (``continue``); else, elective only, a paused guard (#163542) that admits sending as-is because
    the request plus output reserve fits the window (``fallthrough``: no prefix rewrite at all); else
    the recoverable tool-result projection when it alone re-measures under the threshold
    (``continue``: re-enter and re-measure, the send-side fit check still runs). ``None`` = summarize.
    Provider-proven overflow only ever takes growth or the summary."""
    grown = grow_fn(agent, compressor, request_pressure_tokens)
    if grown:
        # Never reached the provider: refund like the compression path does.
        _apply_grown_window(agent, compressor, grown)
        v.api_call_count = _refund_api_call(agent, v.api_call_count)
        return "continue"
    if provider_overflow_preflight:
        return None
    if turn_compaction_guard.admits_skip(agent, request_pressure_tokens):
        return "fallthrough"
    projected = _project_instead_of_summary(
        agent, compressor, v.messages, v.active_system_prompt, turn_start, effective_task_id,
        current_pressure_tokens=request_pressure_tokens)
    if projected is v.messages:
        return None
    v.messages = projected
    v.api_call_count = _refund_api_call(agent, v.api_call_count)
    return "continue"


def _cooldown_block_reason(cooldown: Any) -> Optional[str]:
    """The ``cooldown:<s>`` block reason for an active summary-failure cooldown record, or None."""
    if not cooldown:
        return None
    remaining = cooldown.get("remaining_seconds") if isinstance(cooldown, dict) else None
    seconds = float(remaining) if isinstance(remaining, (int, float)) and not isinstance(remaining, bool) else 0.0
    return f"cooldown:{max(0.0, seconds):.0f}"


def _pass_noop_signal(agent: Any, *, unchanged: bool) -> Optional[str]:
    """Why an automatic pass left the rows ``unchanged`` without failing: ``"lock"`` when another path holds
    the compaction lock, the transient guard's block reason when one no-oped it, else None."""
    from agent.compaction.conversation_compression import compression_blocked_transiently, compression_skipped_due_to_lock

    if not unchanged:
        return None
    if compression_skipped_due_to_lock(agent):
        return "lock"
    return agent._compression_blocked_transient if compression_blocked_transiently(agent) else None


def overflow_noop_deferral_reason(agent: Any, request_tokens: int, signal: Optional[str]) -> Optional[str]:
    """``"lock"`` / ``"transient_block"`` when the shared verdict (``CompactionSession.evaluate``) says a
    provider-proven overflow that *signal* left unshrunk is a benign deferral; None when it may exhaust.

    *signal* is ``"lock"`` (another path holds the compaction lock) or a block reason: the one the pass
    published, the one admission declined with, or the one the session's ``on_overflow`` verdict named. A
    held lock or a latch that lapses on its own clock is never proof the request cannot shrink, so it must
    not end the turn as ``compression_exhausted`` (the gateway resets the session on that); a block that can
    be re-armed every turn (``unread_rows``) defers a bounded number of consecutive overflow turns. Only those
    deferrals count, in the agent's ``CompactionTurnState`` under the current session stamp; a lock wait, a
    self-clearing pause, a committed compaction on any path, an answered request (with usage or without) or a
    session-state reset clears the streak; a pass that committed nothing does not (``note_overflow_progress``)."""
    if not signal:
        return None
    from agent.compaction.decision import CompactionSnapshot, self_clearing
    from agent.compaction.turn.admission import compaction_turn_state, decision_session, session_stamp

    # ``admission`` is always given here, so the session reads no latch.
    session = decision_session(agent)
    state, stamp = compaction_turn_state(agent), session_stamp(agent)
    lock = signal == "lock"
    storage_block = not lock and not self_clearing(signal)  # re-armed every turn while rows cannot be read
    decision = session.evaluate(
        CompactionSnapshot(
            prompt_tokens=request_tokens, threshold_tokens=session.policy.threshold,
            context_window=session.policy.context_length, strategy="sync", prepared_enabled=False, lock_held=lock,
            turn_fits_window=False, has_pending_prepared=False, is_overflow=True,
            new_messages_since_last_compaction=0,
            overflow_deferrals=state.deferral_streak(stamp) if storage_block else 0,
        ),
        now_monotonic=time.monotonic(), now_wall=time.time(), admission=(False, None if lock else signal),
    )
    if not decision.is_benign_deferral:
        return None
    state.note_overflow_deferral(stamp, storage_block=storage_block)
    return "lock" if decision.action == "defer_lock" else "transient_block"


def _session_stamp(agent: Any) -> tuple[Any, int]:
    """See ``admission.session_stamp`` (the one definition)."""
    from agent.compaction.turn.admission import session_stamp

    return session_stamp(agent)


def _overflow_deferral_streak(agent: Any) -> int:
    """Consecutive ``unread_rows`` overflow deferrals counted since the agent's last session-state reset. A
    run counted before a ``/new``, ``/resume`` or ``/branch`` (or before a switch away and back) is not this
    session's run."""
    from agent.compaction.turn.admission import compaction_turn_state

    return compaction_turn_state(agent).deferral_streak(_session_stamp(agent))


def note_overflow_progress(agent: Any) -> None:
    """The conversation moved forward: a compaction committed or the provider answered a request. Ends any
    run of ``unread_rows`` overflow deferrals and forgets a request resent through a summary cooldown.
    Called by the one place each event happens (the compaction commit and the accepted-response ledger),
    so every compaction path and every reply, with usage or without, clears the same state."""
    from agent.compaction.turn.admission import compaction_turn_state

    compaction_turn_state(agent).note_overflow_progress()


def _note_cooldown_resend(agent: Any, cooldown: Any) -> None:
    """A provider-rejected request is resent during a summary cooldown because the local estimate says it
    now fits. Remember the window it was judged against and when the cooldown lapses."""
    from agent.compaction.turn.admission import compaction_turn_state

    remaining = cooldown.get("remaining_seconds") if isinstance(cooldown, dict) else None
    seconds = float(remaining) if isinstance(remaining, (int, float)) and not isinstance(remaining, bool) else 0.0
    compaction_turn_state(agent).record_cooldown_resend(
        _session_stamp(agent), int(agent.context_compressor.context_length or 0),
        time.monotonic() + max(0.0, seconds),
    )


def cooldown_resend_deferral(
    agent: Any, messages: list[dict[str, Any]], conversation_history: Any, api_call_count: int,
) -> Optional[dict[str, Any]]:
    """The provider rejected again a request that was resent during a summary cooldown on a local fit
    estimate. While the cooldown holds and the provider stated no smaller window than the one the resend
    was judged against, compressing now would buy the summary calls the cooldown exists to prevent, and
    exhausting would reset a chat that only has to wait: defer the turn (``transient_block``). Returns the
    deferred turn result, or None when recovery should proceed. Consumes the record either way."""
    from agent.compaction.turn.admission import compaction_turn_state

    state = compaction_turn_state(agent)
    if state.overflow_cooldown_resend is None:
        return None
    record = state.take_cooldown_resend(_session_stamp(agent), time.monotonic())
    if record is None:
        return None
    if int(agent.context_compressor.context_length or 0) < record.window:
        return None  # the provider stated a smaller window: compressing to it is real progress
    from agent.conversation_loop import _compression_deferred_result

    agent._persist_session(messages, conversation_history)
    return _compression_deferred_result(agent, messages, api_call_count, reason="transient_block")


def _overflow_noop_deferral(
    agent: Any, v: PreflightGateVerdict, request_tokens: int, signal: Optional[str],
) -> Optional[dict[str, Any]]:
    """The soft ``compression_deferred`` result for a provider-proven overflow, still over the window, that
    *signal* left unshrunk (see ``overflow_noop_deferral_reason``); None when the turn may exhaust."""
    reason = overflow_noop_deferral_reason(agent, request_tokens, signal)
    if reason is None:
        return None
    from agent.conversation_loop import _compression_deferred_result

    agent._persist_session(v.messages, v.conversation_history)
    return _compression_deferred_result(agent, v.messages, v.api_call_count, reason=reason)


def run_preflight_compression(
    agent: Any, v: PreflightGateVerdict, *, compressor: Any, request_pressure_tokens: int,
    provider_overflow_preflight: bool, defer_preflight: Any, moa_prepared_request: Any,
    system_message: Any, user_message: Any, max_compression_attempts: int, effective_task_id: Any,
    turn_compaction_guard: TurnCompactionGuard, turn_start: Optional[int] = None,
) -> PreflightGateVerdict:
    """The pre-API decision, asked of the agent's ``CompactionSession.before_request`` (host holds: attempt
    budget, review fork, progress latch, noisy estimate, failure cooldown; then the engine's latches), rebinding
    the loop locals on ``v`` and setting
    ``v.action``. A compression pass that never reaches the provider refunds the
    call/budget in every branch (skip, re-run, timeout) so ``api_call_count`` never
    over-reports; a lock/transient skip, or a proactive pass that timed out on a request
    that fits the window (sent uncompressed), refunds the attempt and leaves the progress
    blocker unarmed. A forced provider-overflow preflight that any gate blocks fails
    closed while still over the window (llama.cpp may silently truncate). ``turn_compaction_guard`` may pause the elective
    pass for the rest of the turn (#163542); a provider-proven overflow pass never consults it."""
    from agent.compaction._feasibility import ensure_compression_feasibility_checked
    from agent.compaction.persistence.locks import request_fits_with_output_reserve
    from agent.context_engine import automatic_compaction_status_message
    from agent.turn_context import _review_fork_first_request_pending, timed_out_request_fits_window
    from agent.compaction.modes.prepared import defer_for_running_prepared
    from agent.turn_interrupt_exit import is_interrupt_requested
    from agent.compaction.conversation_compression import PRE_API_COMPRESSION_STATUS_TEMPLATE
    from agent.compaction.persistence.locks import context_compression_timed_out
    from agent.compaction.transcript_anchors import conversation_history_after_compression
    from agent.compaction.route_plan import route_plan_for_agent
    from agent.conversation_loop import (
        _COMPRESSION_TIMEOUT_FINAL_RESPONSE, _HANDOFF_SKIP_FINAL_RESPONSE,
        _compression_deferred_result, _maybe_grow_local_window, _provider_overflow_exhausted_result,
        _should_skip_model_call_for_reference_handoff,
    )

    def _done(action: str, result: Optional[dict[str, Any]] = None) -> PreflightGateVerdict:
        v.action, v.result = action, result
        return v

    def _exhausted_result() -> dict[str, Any]:
        return _provider_overflow_exhausted_result(
            agent, v.messages, v.conversation_history, v.api_call_count, request_pressure_tokens,
            max_compression_attempts,
        )

    agent._deferred_prepared_pass = None
    from agent.compaction.turn.admission import RequestFacts, is_latch_block

    _noop_signal: Optional[str] = None
    _verdict = None
    _many = len(v.messages) > 1
    if _many and agent.compression_enabled and v.compression_attempts < max_compression_attempts:
        # Aux clamp must land before the first compaction fires on the main-window threshold (#114707).
        # Before the cooldown read: a moved compression route clears the previous summariser's cooldown.
        ensure_compression_feasibility_checked(agent, request_pressure_tokens)
    _compression_cooldown = _active_cooldown(compressor)
    _facts = RequestFacts(
        attempts_remaining=max_compression_attempts - v.compression_attempts,
        cooldown=_cooldown_block_reason(_compression_cooldown),
        review_fork_pending=_review_fork_first_request_pending(agent),
        preflight_blocked=bool(v._preflight_compression_blocked),
        defer_to_real_usage=bool(defer_preflight(request_pressure_tokens)),
    )
    _engine_reading = None
    if _many:
        # The session decides; a provider-proven overflow is re-checked past the elective holds and cooldown latch.
        _verdict, _engine_reading = _request_verdict(
            agent, compressor, request_pressure_tokens, overflow=provider_overflow_preflight, facts=_facts,
        )
    if (
        _verdict is not None and _verdict.allow
        and not defer_for_running_prepared(
            agent, v.messages, request_pressure_tokens, provider_overflow=provider_overflow_preflight,
            active_system_prompt=v.active_system_prompt,
        )
    ):
        _pre_action = _relief_before_summary(
            agent, v, compressor, request_pressure_tokens, provider_overflow_preflight,
            turn_compaction_guard, turn_start, effective_task_id, _maybe_grow_local_window,
        )
        if _pre_action != "fallthrough" and moa_prepared_request is not None:
            v.pending_moa_prepared_request = moa_prepared_request
        if _pre_action is not None:
            return _done(_pre_action)
        agent._deferred_prepared_pass = None
        v.compression_attempts += 1
        # Compression is running: reset the blocked-overflow warning dedup so a
        # later blocked turn warns again.
        _clear_overflow_warn(agent)
        # After the relief ladder: a grown local window is part of the route this pass reports.
        plan = route_plan_for_agent(agent, compressor=compressor)
        _threshold, _context_length = plan.threshold_tokens, plan.context_window
        logger.info(
            "Pre-API compression: ~%s request tokens >= %s threshold "
            "(context=%s, attempt=%s/%s)",
            f"{request_pressure_tokens:,}",
            f"{_threshold:,}",
            f"{_context_length:,}" if _context_length else "unknown",
            v.compression_attempts,
            max_compression_attempts,
        )
        _pre_api_status = automatic_compaction_status_message(
            compressor,
            phase="pre_api",
            default_message=PRE_API_COMPRESSION_STATUS_TEMPLATE.format(
                tokens=request_pressure_tokens
            ),
            approx_tokens=request_pressure_tokens,
            threshold_tokens=_threshold,
            context_length=_context_length,
            model=agent.model,
            attempt=v.compression_attempts,
            max_attempts=max_compression_attempts,
        )
        if _pre_api_status:
            agent._emit_status(_pre_api_status)
        v._last_preflight_pressure = request_pressure_tokens
        _pre_api_input = v.messages
        from agent.interrupt_control import (
            detach_undispatched_steer_rows,
            reattach_undispatched_steer_rows,
        )
        _detached_steers = detach_undispatched_steer_rows(agent, v.messages)
        try:
            v.messages, v.active_system_prompt = agent._compress_context(
                v.messages, system_message, approx_tokens=request_pressure_tokens,
                task_id=effective_task_id, trigger="pre_api",
                **({"bypass_cooldown": True} if provider_overflow_preflight else {}),
            )
            if is_interrupt_requested(agent):
                # Stop wins: a pass cut short by Stop proves nothing (even if a timeout raced
                # the unwind), so never mark _compression_timeout_exhausted or fail closed.
                # begin_iteration then breaks as interrupted.
                v.compression_attempts -= 1
                v._last_preflight_pressure = None
                v.api_call_count = _refund_api_call(agent, v.api_call_count)
                v.conversation_history = conversation_history_after_compression(
                    agent, v.messages, v.conversation_history
                )
                return _done("continue")
            _timed_out = context_compression_timed_out(agent)
            # A provider-proven overflow is not refuted by the local estimate fitting the window.
            _send_uncompressed = (
                _timed_out and not provider_overflow_preflight
                and timed_out_request_fits_window(agent, request_pressure_tokens)
            )
            if _timed_out and not _send_uncompressed:
                # Progress-aware timeout: never reached the provider — refund the
                # call/budget and stop; an overflow retry would only re-compress.
                v.api_call_count = _refund_api_call(agent, v.api_call_count)
                v.final_response = _COMPRESSION_TIMEOUT_FINAL_RESPONSE
                v.failed = True
                v._compression_timeout_exhausted = True
                v._turn_exit_reason = "context_compression_timeout"
                return _done("break")
            _noop_signal = _pass_noop_signal(agent, unchanged=v.messages is _pre_api_input)
            if _send_uncompressed or _noop_signal:
                # No summary committed (timed out on a fitting request, lock held, cooldown):
                # refund the attempt and leave the progress blocker unarmed.
                v.compression_attempts -= 1
                v._last_preflight_pressure = None
                if v.pending_moa_prepared_request is moa_prepared_request:
                    v.pending_moa_prepared_request = None
            else:
                _reset_retry_state_after_compaction(agent)
                turn_compaction_guard.note_compaction(
                    agent, elective=not provider_overflow_preflight,
                    committed=_compaction_committed(agent, v.messages, _pre_api_input),
                )
                # Re-baseline the flush cursor BEFORE reattaching unpersisted staged steer rows:
                # in-place compaction returns list(messages), so including staged rows here would
                # mark them already durable and drop them from SQLite on the next flush.
                v.conversation_history = conversation_history_after_compression(
                    agent, v.messages, v.conversation_history
                )
                reattach_undispatched_steer_rows(v.messages, _detached_steers)
                _detached_steers = []
                # Never reaches the provider on skip or re-run — refund the call/budget
                # in BOTH cases, else budget leaks and api_call_count over-reports.
                v.api_call_count = _refund_api_call(agent, v.api_call_count)
                if _should_skip_model_call_for_reference_handoff(v.messages, user_message):
                    # Reference-only handoff must not become the active turn after a
                    # completed assistant response.
                    logger.info(
                        "Skipping post-compaction model call: reference-only "
                        "handoff would be the sole active user turn (#80622)"
                    )
                    if not v.final_response:
                        v.final_response = _HANDOFF_SKIP_FINAL_RESPONSE
                    v._turn_exit_reason = "compaction_handoff_not_actionable"
                    return _done("break")
                return _done("continue")
        finally:
            reattach_undispatched_steer_rows(v.messages, _detached_steers)
    elif (
        _verdict is not None and _engine_reading is not None and not provider_overflow_preflight
        and _facts.cooldown and _verdict.reason == _facts.cooldown
        and (_block_reason := _engine_reading()[1])
    ):
        # Summary-LLM cooldown blocks compression: deduped warning only when the engine says the request is
        # over its threshold (it names no block reason below it).
        agent._warn_context_overflow_blocked(
            _block_reason, request_pressure_tokens,
            route_plan_for_agent(agent, compressor=compressor).threshold_tokens,
        )
    elif _verdict is not None and _verdict.reason == "disabled":
        # Uncompressed session guard: compression is disabled, so warn (deduped) when
        # the request exceeds the context window; the turn-context preflight re-arms.
        from agent.compaction.protocols import NoticeSink

        _ctx_len = compressor.context_length
        if isinstance(_ctx_len, int) and _ctx_len > 0 and request_pressure_tokens > _ctx_len and isinstance(agent, NoticeSink):
            agent._warn_uncompressed_context_overflow(request_pressure_tokens, _ctx_len)

    if provider_overflow_preflight:
        # Recovery passes spent, or another gate blocks the forced preflight (e.g. an uncompressible
        # one-message request). Over the window, fail closed: llama.cpp may silently truncate the retry.
        # Recovery that did bring the request under the window is sent, though still over the threshold:
        # exhausting would reset a chat the model can read. A second rejection finds the attempts spent.
        # A pass that no-oped on a held lock or a lapsing guard, or that admission declined for one, defers.
        # So does a summary cooldown that held the pass back: it lapses on its own, and running the pass
        # through it would buy another summary call on a route that just failed. Fit is checked first, so a
        # rebuilt request the model can read is sent rather than deferred.
        if not request_fits_with_output_reserve(agent, request_pressure_tokens):
            _held = _verdict.reason if _verdict is not None and is_latch_block(_verdict) else None
            return _done("return", _overflow_noop_deferral(
                agent, v, request_pressure_tokens,
                _noop_signal or _held or _cooldown_block_reason(_compression_cooldown),
            ) or _exhausted_result())
        if _compression_cooldown:
            # Sent on a local estimate: a second rejection while the cooldown holds defers rather than
            # compressing through it (``cooldown_resend_deferral``).
            _note_cooldown_resend(agent, _compression_cooldown)
        v._provider_overflow_recovery_pending = False
    return _done("fallthrough")


@dataclass
class PostToolCompressionVerdict:
    """``end_turn`` True → a reference-only compaction handoff would be the sole active
    user turn: stop without another model call (``final_response`` /
    ``turn_exit_reason`` set)."""

    end_turn: bool
    messages: list[dict[str, Any]]
    active_system_prompt: Any
    conversation_history: Any
    compression_attempts: int
    final_response: Any
    turn_exit_reason: Any
    current_turn_user_idx: int


def compress_after_tool_results(
    agent: Any, *, messages: list[dict[str, Any]], system_message: Any, user_message: Any,
    active_system_prompt: Any, conversation_history: Any, compression_attempts: int,
    max_compression_attempts: int, effective_task_id: Any, final_response: Any,
    turn_exit_reason: Any, current_turn_user_idx: int, turn_compaction_guard: TurnCompactionGuard,
    plugin_user_context: Any = "", ext_prefetch_cache: Any = "", recall_state: Any = None,
) -> PostToolCompressionVerdict:
    """Post-tool-call compression decision. Pressure comes from API-reported
    ``prompt_tokens`` (a tight lower bound; thinking models inflate completion tokens),
    ``0`` right after compression (no real count yet), else the route-aware
    overhead-inclusive estimate. Over threshold but blocked → deduped warning plus the
    deterministic tool-result-only prune, committed only when the engine returns a NEW
    list (never rebuild ``conversation_history`` for it). Elective, so ``turn_compaction_guard``
    can pause it for the rest of the turn (#163542)."""
    from agent.compaction._feasibility import ensure_compression_feasibility_checked
    from agent.compaction.modes.prepared import defer_for_running_prepared
    from agent.compaction.route_plan import route_plan_for_agent
    from agent.compaction.conversation_compression import compression_skipped_due_to_lock
    from agent.compaction.transcript_anchors import conversation_history_after_compression
    from agent.conversation_loop import (
        _HANDOFF_SKIP_FINAL_RESPONSE, _midturn_request_pressure_tokens,
        _should_skip_model_call_for_reference_handoff,
    )
    from agent.model_metadata import estimate_request_tokens_rough
    from agent.turn_surface_tools import request_tools

    def _verdict(end_turn: bool) -> PostToolCompressionVerdict:
        return PostToolCompressionVerdict(
            end_turn=end_turn, messages=messages, active_system_prompt=active_system_prompt,
            conversation_history=conversation_history, compression_attempts=compression_attempts,
            final_response=final_response, turn_exit_reason=turn_exit_reason,
            current_turn_user_idx=current_turn_user_idx,
        )

    agent._deferred_prepared_pass = None
    _compressor = agent.context_compressor
    # A new checkpoint must reach the provider before stale usage can trigger
    # local compression, overflow warnings, or destructive tool-result pruning.
    if _awaiting_real_usage(_compressor):
        return _verdict(False)
    # Real usage decides: the anchor is the provider's last prompt count plus a rough delta for
    # ONLY the tool results appended since (the raw last_prompt_tokens ignores them). Right after
    # a compaction (-1 sentinel) there is no real count yet: never treat the schema-heavy rough
    # figure as pressure. The whole-request rough estimate is the last resort (usage-less
    # provider, post-disconnect, gateway restart), kept route-aware (#96995/#97602).
    from agent.compaction.context_accounting import anchored_context_tokens

    _anchored = anchored_context_tokens(messages, getattr(agent, "_usage_anchor", None))
    if _anchored is not None:
        _real_tokens = _anchored
    elif _compressor.last_prompt_tokens > 0:
        # Only prompt_tokens: thinking models inflate completion_tokens with
        # reasoning that uses no context → premature compression. (#12026)
        _real_tokens = _compressor.last_prompt_tokens
    elif _compressor.last_prompt_tokens == -1:
        _real_tokens = 0
    else:
        _real_tokens = _midturn_request_pressure_tokens(
            agent, messages, active_system_prompt or "",
            estimate_request_tokens_rough(messages, tools=request_tools(agent, agent.tools) or None),
        )

    from agent.compaction.turn.admission import ATTEMPTS_EXHAUSTED, TURN_GUARD_PAUSED, RequestFacts, is_latch_block

    if agent.compression_enabled and compression_attempts < max_compression_attempts:
        ensure_compression_feasibility_checked(agent, _real_tokens)
        # A mid-turn model switch or fallback re-derives a plugin engine's trigger: resolving the plan has
        # an over-window one adopt the plan's again before the session asks the engine below.
        route_plan_for_agent(agent, compressor=_compressor)
    _decision, _admission = _request_verdict(agent, _compressor, _real_tokens, facts=RequestFacts(
        attempts_remaining=max_compression_attempts - compression_attempts,
        awaiting_real_usage=_awaiting_real_usage(_compressor),
        turn_guard_paused=turn_compaction_guard.admits_skip(agent, _real_tokens),
    ))
    if _decision.allow:
        if defer_for_running_prepared(agent, messages, _real_tokens, active_system_prompt=active_system_prompt):
            return _verdict(False)
        _projected = _project_instead_of_summary(
            agent, _compressor, messages, active_system_prompt, current_turn_user_idx, effective_task_id,
            current_pressure_tokens=_real_tokens,
            request_context=_unstamped_request_context(
                messages, current_turn_user_idx, ext_prefetch_cache or "", plugin_user_context or "",
                agent=agent, recall_state=recall_state,
            ))
        if _projected is not messages:
            messages = _projected
            return _verdict(False)
        agent._deferred_prepared_pass = None
        compression_attempts += 1
        # Compression is running: reset blocked-overflow warning dedup so a
        # future blocked turn can warn again.
        _clear_overflow_warn(agent)
        agent._safe_print("  ⟳ compacting context…")
        _post_tool_input = messages
        # Pass overhead-aware _real_tokens, not last_prompt_tokens (0 in the
        # no-usage fallback), so the overflow guard sees the true size.
        from agent.interrupt_control import (
            detach_undispatched_steer_rows,
            reattach_undispatched_steer_rows,
        )
        _detached_steers = detach_undispatched_steer_rows(agent, messages)
        _post_tool_committed = False
        try:
            messages, active_system_prompt = agent._compress_context(
                messages, system_message, approx_tokens=_real_tokens, task_id=effective_task_id, trigger="post_tool",
            )
            if messages is _post_tool_input and compression_skipped_due_to_lock(agent):
                compression_attempts -= 1
            else:
                # Re-baseline BEFORE reattaching unpersisted staged steer rows so in-place
                # compaction does not treat them as already durable in SQLite.
                conversation_history = conversation_history_after_compression(
                    agent, messages, conversation_history
                )
                _post_tool_committed = True
        finally:
            reattach_undispatched_steer_rows(messages, _detached_steers)
        if _post_tool_committed:
            turn_compaction_guard.note_compaction(
                agent, elective=True, committed=_compaction_committed(agent, messages, _post_tool_input)
            )
            if _should_skip_model_call_for_reference_handoff(messages, user_message):
                logger.info(
                    "Skipping post-tool compaction model call: "
                    "reference-only handoff would be the sole "
                    "active user turn (#80622)"
                )
                if not final_response:
                    final_response = _HANDOFF_SKIP_FINAL_RESPONSE
                turn_exit_reason = "compaction_handoff_not_actionable"
                return _verdict(True)
            current_turn_user_idx = _reanchor(agent, messages, user_message)
    elif _decision.reason != "disabled":
        # Over threshold but compression blocked (cooldown/anti-thrash): deduped
        # warning so context can't silently overflow. An exhausted per-turn budget is named
        # ``attempts_exhausted:<n>`` when the engine would otherwise run (#101889); a turn-paused
        # guard already warned once, so it makes no attempts claim.
        _block_reason = _decision.reason if is_latch_block(_decision) else None
        if _decision.reason in (ATTEMPTS_EXHAUSTED, TURN_GUARD_PAUSED):
            _engine_allows, _engine_reason = _admission()
            _block_reason = _engine_reason
            if _engine_allows and _decision.reason == ATTEMPTS_EXHAUSTED and not turn_compaction_guard.paused:
                _block_reason = f"attempts_exhausted:{compression_attempts}"
        if _block_reason:
            agent._warn_context_overflow_blocked(_block_reason, _real_tokens, int(_compressor.threshold_tokens or 0))
        from agent.interrupt_control import (
            detach_undispatched_steer_rows,
            reattach_undispatched_steer_rows,
        )
        _detached_steers = detach_undispatched_steer_rows(agent, messages)
        try:
            messages = _proactive_tool_result_prune(
                agent, _compressor, messages, _real_tokens, turn_start=current_turn_user_idx,
                effective_task_id=effective_task_id)
        finally:
            reattach_undispatched_steer_rows(messages, _detached_steers)
    return _verdict(False)


def _project_instead_of_summary(
    agent: Any, compressor: Any, messages: list, system_prompt: Any, turn_start: int | None, effective_task_id: Any,
    *, current_pressure_tokens: int = 0, request_context: str = "",
) -> list:
    """Before an elective summary: the recoverable tool-result prune (byte-exact archive + pointer stub,
    running turn kept), committed only when the projected request re-measures under the threshold. Returns
    the projected list, else the same ``messages`` object (summary proceeds on untouched rows, so the
    summarizer still reads the originals). The summary would rewrite the prefix anyway, so the prune enters
    on its cold-cache gate; its runway/credit accounting follows the real cache state.

    Fit: the projected rows rewrite the anchored prefix, so they are re-measured rough. Everything the caller's
    pressure carried beyond the rough rows (the provider-vs-rough gap of an anchored reading, request-only
    prefill/system/turn context, the assembled extras) is kept as one overhead, or the request-only part
    alone when the caller measured less (``request_context``: the turn's plugin/memory context the next
    request adds). Under a usage anchor that prices the rows, the projected request is read through the anchor
    re-priced for the rewrite (the provider count less the removed rough size: the whole gap kept), which is
    installed on commit, so the next request assembly reads the same anchored figure; it is never floored at
    the pre-projection real reading, which priced the bodies being stubbed. Without such an anchor the next
    assembly floors at the last real reading, so the fit does too. A MoA route is never projected: its advisor
    guidance is request-only, absent from the anchor and unknown post-tool. The rewrite holds the session
    compression lock (skipped while another holder has it) and releases it before any fallback summary.
    Engines without explicit ``accept`` are not projected."""
    if _prune_hook(compressor, explicit_accept=True) is None or agent.provider == "moa":
        return messages
    from agent import turn_context as _tc
    from agent.codex_responses_adapter import has_replayable_native_compaction_checkpoint
    from agent.conversation_loop import _pressure_with_real_floor
    from agent.interrupt_control import detach_undispatched_steer_rows, reattach_undispatched_steer_rows
    from agent.prompt_cache_clock import prompt_cache_is_cold
    from agent.compaction.context_accounting import anchored_context_tokens, repriced_usage_anchor

    if has_replayable_native_compaction_checkpoint(agent, messages):
        # Rows before a replayable native Responses checkpoint are excluded from the wire request,
        # so stubbing them removes zero wire bytes while repricing would falsely drop prompt_tokens.
        return messages

    pressure = int(current_pressure_tokens or 0)
    rough_before = _tc._preflight_request_tokens(agent, messages, system_prompt or "", anchored=False)
    request_only = _request_only_tokens(agent, request_context)
    overhead = max(pressure - rough_before, request_only)
    anchor = agent._usage_anchor
    anchored_before = anchored_context_tokens(messages, anchor)
    carried = max(pressure - anchored_before, 0) if anchored_before is not None else 0
    with _session_compression_lock(agent) as locked:
        if not locked:
            return messages
        detached = detach_undispatched_steer_rows(agent, messages)
        result, repriced = messages, None
        try:
            def _projected_pressure(projected: list) -> int:
                measured = [*projected, *detached] if detached else projected
                rough = _tc._preflight_request_tokens(agent, measured, system_prompt or "", anchored=False)
                anchor_after = repriced_usage_anchor(anchor, messages, projected) if anchored_before is not None else None
                reading = anchored_context_tokens(measured, anchor_after) if anchor_after is not None else None
                if reading is None:
                    return _pressure_with_real_floor(compressor, rough + overhead)
                return max(reading + carried, rough + request_only)

            result = _proactive_tool_result_prune(
                agent, compressor, messages, 0, turn_start=turn_start, effective_task_id=effective_task_id,
                cold_cache=True, account_as_cold=prompt_cache_is_cold(agent),
                accept=lambda projected: not _request_verdict(agent, compressor, _projected_pressure(projected))[0].allow)
            if result is not messages:
                # Re-priced on the rows without staged steers, before they are reattached.
                repriced = _repriced_anchors(agent, anchor if anchored_before is not None else None, messages, result)
        finally:
            reattach_undispatched_steer_rows(result, detached)
        if repriced is not None:
            _commit_projected_sizes(agent, compressor, anchor, *repriced)
    return result


def _repriced_anchors(agent: Any, anchor: Any, before: list, after: list) -> tuple[Optional[dict], Any]:
    """``(usage anchor, turn-base anchor)`` re-priced for a committed projection. The usage anchor is None when
    none priced *before*. The turn base is the same re-priced object when it was the same anchor (identity is
    what ``release_discarded_reply`` compares), else re-priced on its own, else left as it was."""
    from agent.compaction.context_accounting import repriced_usage_anchor

    usage = repriced_usage_anchor(anchor, before, after) if anchor is not None else None
    turn_base = agent._turn_base_usage_anchor
    if turn_base is anchor and usage is not None:
        return usage, usage
    if isinstance(turn_base, dict) and turn_base is not anchor:
        return usage, repriced_usage_anchor(turn_base, before, after) or turn_base
    return usage, turn_base


def _commit_projected_sizes(agent: Any, compressor: Any, anchor: Any, usage: Optional[dict], turn_base: Any) -> None:
    """After a committed projection no recorded context size may still describe the pre-projection rows:
    install the re-priced anchors, let the engine roll back a speculative seed and credit its real readings by
    the provider count the anchor lost (the gap kept), and move the interrupted-turn display snapshot along so
    a Stop before any response cannot restore a pre-projection count."""
    from agent.compaction.stubs import ProactivePruneMixin
    from agent.compaction.context_accounting import set_usage_anchor

    credit = 0
    if usage is not None:
        credit = int(anchor["prompt_tokens"]) - int(usage["prompt_tokens"])
        set_usage_anchor(agent, usage, turn_base=turn_base is usage, reading=False)
    if turn_base is not usage:
        agent._turn_base_usage_anchor = turn_base
    if not isinstance(compressor, ProactivePruneMixin):
        return
    compressor.note_projection_committed(credit)
    snapshot = agent._turn_preflight_display_snapshot
    if isinstance(snapshot, int) and not isinstance(snapshot, bool):
        agent._turn_preflight_display_snapshot = compressor.last_prompt_tokens


def _unstamped_request_context(
    messages: list[dict[str, Any]], current_turn_user_idx: int,
    ext_prefetch_cache: str, plugin_user_context: str, *, agent: Any = None, recall_state: Any = None,
) -> str:
    """Return turn-injected context only when not already stamped onto the measured user row. A stamp that is not the full
    composition (recall the model can already see left out of it) is still what the next request sends: with the turn's
    ``recall_state`` the measured row adds exactly ``request_context_increment`` (the recall a stamped string row still lacks,
    else nothing); when that is undecidable (an unstamped row that composes live) or without the state, the whole composition
    is counted as before."""
    from agent.memory_context import compose_multimodal_context_part, request_context_increment
    ctx = compose_multimodal_context_part(ext_prefetch_cache, plugin_user_context) or ""
    if not ctx or not (0 <= current_turn_user_idx < len(messages)):
        return ctx
    row = messages[current_turn_user_idx]
    if not isinstance(row, dict):
        return ctx
    api_content = row.get("api_content")
    if isinstance(api_content, str) and ctx in api_content:
        return ""
    content = row.get("content")
    if isinstance(content, list) and any(
        isinstance(part, dict) and isinstance(part.get("text"), str) and ctx in part["text"]
        for part in content
    ):
        return ""
    if agent is not None and recall_state is not None:
        increment = request_context_increment(agent, recall_state, messages, current_turn_user_idx, ext_prefetch_cache,
                                              plugin_user_context)
        if increment is not None:
            return increment
    return ctx


def _request_only_tokens(agent: Any, request_context: str) -> int:
    """Rough tokens the next request adds outside the transcript and the active system prompt: prefill
    messages, the ephemeral system prompt and the turn's injected plugin/memory context."""
    from agent.model_metadata import estimate_messages_tokens_rough, estimate_tokens_rough

    prefill, ephemeral = agent.prefill_messages, agent.ephemeral_system_prompt
    return (
        (estimate_messages_tokens_rough(prefill) if isinstance(prefill, list) and prefill else 0)
        + (estimate_tokens_rough(ephemeral) if isinstance(ephemeral, str) and ephemeral else 0)
        + (estimate_tokens_rough(request_context) if request_context else 0)
    )


@contextlib.contextmanager
def _session_compression_lock(agent: Any) -> Iterator[bool]:
    """Hold the durable session compression lock for an elective history rewrite. Yields ``False`` (skip)
    while another holder has it or the lock lookup/acquire fails; ``True`` without a lock only where the
    summary path also runs unlocked (no store or session, or a store without the lock API)."""
    from agent.agent_init_session import agent_interface
    from agent.compaction.conversation_compression import _compression_lock_holder, _resolve_lock_api

    db, sid, store = agent._session_db, agent.session_id or "", agent_interface(agent)
    try_acquire, lookup_error = _resolve_lock_api(db, store)
    if lookup_error is None and (try_acquire is None or not sid):
        yield True
        return
    holder = _compression_lock_holder(agent)
    try:
        acquired = lookup_error is None and bool(try_acquire(sid, holder, ttl_seconds=300.0))
    except Exception:  # health: allow BLE001 -- a failed acquire skips the elective rewrite (fail closed)
        logger.debug("projection compression lock acquire failed; skipping", exc_info=True)
        acquired = False
    if not acquired:
        yield False
        return
    try:
        yield True
    finally:
        try:
            if store is not None:
                store.coordination.release_compression_lock(session_id=sid, holder=holder)
            elif db is not None:
                db.release_compression_lock(sid, holder)
        except Exception:  # health: allow BLE001 -- the holder-scoped lease expires on its TTL
            logger.warning("projection compression lock release failed (session=%s)", sid, exc_info=True)


def _prune_hook(compressor: Any, *, explicit_accept: bool = False) -> Any:
    """The engine's ``prune_tool_results_only`` hook, or None. ``explicit_accept``: only an engine that
    declares ``accept`` by name (a ``**kwargs`` hook would ignore the fit check and commit anyway)."""
    from agent.compaction.summary import accepts_keyword_argument
    # An optional engine hook (``ContextEngine`` declares it; duck-typed engines may publish it too).
    prune = getattr(compressor, "prune_tool_results_only", None)
    if not callable(prune) or (explicit_accept and not accepts_keyword_argument(prune, "accept", explicit=True)):
        return None
    return prune


def _proactive_tool_result_prune(
    agent: Any, compressor: Any, messages: list, current_tokens: int, *, turn_start: int | None = None,
    effective_task_id: Any = None, cold_cache: bool | None = None, accept: Any = None,
    account_as_cold: bool | None = None,
) -> list:
    """Proactive tool-result prune (deterministic, no LLM, keeps tail): the pruned list when one
    committed, else the same ``messages`` object. No-op unless proactive_prune_tokens is exceeded;
    commits only past proactive_prune_min_reclaim_tokens so cache breaks stay episodic.

    Withheld while compression.checkpoint_required is armed: the prune rewrites the durable
    transcript between compactions, so no checkpoint precedes it. Gating here, not in the
    compressor, also covers engines that override the hook. Suppression, not refusal (it runs per
    tool iteration); the material stays in context for the checkpointed threshold compaction.
    """
    from agent.compaction.summary import accepts_keyword_argument
    from agent.compaction.turn.admission import compaction_config

    if compaction_config(agent).compression_checkpoint_required:
        from agent.compaction.persistence.store import (
            _prune_would_have_run, _record_checkpoint_gate_suppression,
        )

        if _prune_would_have_run(compressor, current_tokens):
            _record_checkpoint_gate_suppression(agent, "the proactive tool-result prune")
        return messages
    prune = _prune_hook(compressor, explicit_accept=accept is not None)
    if prune is None:
        return messages
    # The built-in prunes only a session with a store row; it opts in to that gate, so a plugin engine
    # that keeps its own originals is never held to the built-in's private fields.
    if getattr(compressor, "prune_needs_session_store", False) and not (
            getattr(compressor, "_session_db", None) is not None and getattr(compressor, "_session_id", "")):
        return messages
    kwargs: dict[str, Any] = {"current_tokens": current_tokens}
    if accept is not None:
        kwargs["accept"] = accept
    if accepts_keyword_argument(prune, "cold_cache"):  # older plugin engines keep their signature
        from agent.prompt_cache_clock import prompt_cache_is_cold

        kwargs["cold_cache"] = prompt_cache_is_cold(agent) if cold_cache is None else cold_cache
    if account_as_cold is not None and accepts_keyword_argument(prune, "account_as_cold"):
        kwargs["account_as_cold"] = account_as_cold
    if isinstance(turn_start, int) and accepts_keyword_argument(prune, "turn_start"):
        kwargs["turn_start"] = turn_start  # the running turn is never shortened
    try:
        pruned_msgs, pruned_n = prune(messages, **kwargs)
    except Exception:
        logger.debug("proactive tool-result prune failed; skipping", exc_info=True)
        return messages
    # Standard no-op caller contract: only commit when the engine returned a NEW list object
    # with a non-zero count. Do NOT rebuild conversation_history: rows already carry
    # _DB_PERSISTED_MARKER, and on a stale in-place flag the helper could seed unpersisted rows.
    if not pruned_n or pruned_msgs is messages:
        return messages
    return publish_committed_prune(agent, messages, pruned_msgs, pruned_n, effective_task_id)


def publish_committed_prune(
    agent: Any, messages: list, pruned_msgs: list, pruned_n: int, effective_task_id: Any, *,
    overflow_reason: str | None = None,
) -> list:
    """After a tool-result prune committed (proactive, or provider-overflow recovery with ``overflow_reason``):
    publish it and reset the repeat-read dedup. Returns ``pruned_msgs``."""
    from agent.tool_guardrails import _reset_read_dedup_caches
    from agent.compaction.ui.display import publish_prune

    # The proactive prune keeps the four-argument call: ``ui.display`` loads with the agent, so a process that
    # outlived ``hermes update`` may hold a copy without ``overflow_reason`` while this module loads fresh.
    reason = {} if overflow_reason is None else {"overflow_reason": overflow_reason}
    publish_prune(agent, messages, pruned_msgs, pruned_n, **reason)
    if effective_task_id is not None:
        # A committed prune is a content-loss boundary like compaction: demoted skill_view / read_file
        # bodies survive only as one-line markers, so the repeat-read dedup must stop answering
        # "unchanged" for them or the reload the marker asks for is refused.
        _reset_read_dedup_caches(
            effective_task_id, session_id=agent.session_id or "", agent=agent, messages=pruned_msgs)
    return pruned_msgs


# Pre-API pressure gate for the turn loop: the Ollama runtime-context floor, the provider-overflow
# re-check arming, the insufficient-progress blocker (compares fully assembled requests, not raw
# ``messages``) and the call into ``run_preflight_compression``.


def run_preflight_gate(
    agent: Any, *, request_pressure_tokens: Any, _moa_prepared_request: Any,
    pending_moa_prepared_request: Any, messages: Any, system_message: Any, user_message: Any,
    active_system_prompt: Any, conversation_history: Any, api_call_count: Any,
    compression_attempts: Any, max_compression_attempts: Any, effective_task_id: Any,
    final_response: Any, failed: Any, _turn_exit_reason: Any, _compression_timeout_exhausted: Any,
    _preflight_compression_blocked: Any, _provider_overflow_recovery_pending: Any,
    _last_preflight_pressure: Any, turn_compaction_guard: Any, current_turn_user_idx: Any = None,
) -> PreflightGateVerdict:
    """Run the pre-API guard chain in the original order. ``_last_preflight_pressure`` is
    consumed here (set to None) and re-armed only by a compression pass, so a blocked
    preflight never compares against a stale figure."""
    from agent.message_metadata import append_message
    from agent.turn_context import _compression_warrants_another_preflight_pass
    from agent.conversation_loop import _ollama_context_limit_error
    from agent.compaction.route_plan import route_plan_for_agent
    from agent.compaction.turn.admission import decision_session, overflow_needs_pass

    v = PreflightGateVerdict(
        action="fallthrough", pending_moa_prepared_request=pending_moa_prepared_request,
        messages=messages, active_system_prompt=active_system_prompt,
        conversation_history=conversation_history, api_call_count=api_call_count,
        compression_attempts=compression_attempts, final_response=final_response, failed=failed,
        _turn_exit_reason=_turn_exit_reason,
        _compression_timeout_exhausted=_compression_timeout_exhausted,
        _preflight_compression_blocked=_preflight_compression_blocked,
        _provider_overflow_recovery_pending=_provider_overflow_recovery_pending,
        _last_preflight_pressure=None,
    )

    _runtime_context_error = _ollama_context_limit_error(agent, request_pressure_tokens)
    if _runtime_context_error:
        v.final_response = _runtime_context_error
        v.failed = True
        v._turn_exit_reason = "ollama_runtime_context_too_small"
        append_message(messages, {"role": "assistant", "content": v.final_response})
        agent._emit_diagnostic_status("❌ Ollama runtime context is too small for Hermes tool use")
        v.api_call_count -= 1
        agent._api_call_count = v.api_call_count
        with suppress(Exception):
            agent.iteration_budget.refund()
        v.action = "break"
        return v

    # Pre-API pressure check: tool results grow a turn and last_prompt_tokens lags
    # them. The session decides (``run_preflight_compression``).
    _compressor = agent.context_compressor
    _plan = route_plan_for_agent(agent, compressor=_compressor)
    _preflight_threshold = _plan.threshold_tokens
    # Post-truncation re-check: a rebuilt request already under the threshold needs no forced pass.
    _provider_overflow_preflight = bool(_provider_overflow_recovery_pending) and overflow_needs_pass(
        decision_session(agent), request_pressure_tokens,
    )
    if _provider_overflow_recovery_pending and not _provider_overflow_preflight:
        # The outer-loop rebuild includes system prompt, request-only injections and
        # tool schemas; only that full request with output runway may be sent.
        v._provider_overflow_recovery_pending = False
    # Compare fully assembled requests, not raw ``messages`` (which omit
    # api_content, plugin injections, prefills, MoA context, ephemeral system text).
    if (
        _last_preflight_pressure is not None
        and request_pressure_tokens >= _preflight_threshold
        and not _compression_warrants_another_preflight_pass(
            _last_preflight_pressure, request_pressure_tokens, _preflight_threshold
        )
    ):
        # Stop proactive retries this turn without consuming the shared overflow-
        # recovery budget; the provider's error handler may still compact.
        v._preflight_compression_blocked = True
        logger.warning(
            "Pre-API compression made insufficient progress: ~%s -> "
            "~%s request tokens; skipping additional preflight passes",
            f"{_last_preflight_pressure:,}",
            f"{request_pressure_tokens:,}",
        )
    return run_preflight_compression(
        agent, v, compressor=_compressor, request_pressure_tokens=request_pressure_tokens,
        provider_overflow_preflight=_provider_overflow_preflight,
        # An anchored figure is real usage + delta: never deferred. Only a whole-context rough
        # estimate waits for the provider's count.
        defer_preflight=lambda tokens: _defers_to_real_usage(agent, _compressor, tokens),
        moa_prepared_request=_moa_prepared_request, system_message=system_message,
        user_message=user_message, max_compression_attempts=max_compression_attempts,
        effective_task_id=effective_task_id, turn_compaction_guard=turn_compaction_guard,
        turn_start=current_turn_user_idx if isinstance(current_turn_user_idx, int) else None,
    )
