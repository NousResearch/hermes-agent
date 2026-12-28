"""One compaction-only attempt inside the normal summary lease and cancellation scope."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable
import copy
import logging
from threading import Event

from agent.compaction.turn.grace import automatic, fits, wire_tokens
from agent.compaction.turn.provider import capabilities
from agent.message_metadata import current_turn_token
from agent.route_verdicts import route_visit
from session_rules.turns import STEER_DISPLAY_KIND, turn_row_index
from session_rules.user_provenance import row_provenance_tag

logger = logging.getLogger(__name__)
# A worker inherits the context, not subsequent ContextVar writes. Share a
# cancellation receipt only with this rejection's owner, outside rollback.
_explicit_overflow: ContextVar[Event | None] = ContextVar("explicit_prefix_overflow", default=None)


@dataclass
class _Rollback:
    generation: int | None = None


_rollback: ContextVar[_Rollback | None] = ContextVar("prefix_rollback", default=None)


def request_local_retry(generation):
    if (receipt := _rollback.get()) is not None:
        receipt.generation = generation


def compress_automatic(agent, messages, system, **kwargs):
    """Only a refused prefix commit needs a second, independently fenced local pass."""
    from agent.compaction.attempt import _working_attempt_is_current

    compressor = agent.context_compressor
    receipt = _Rollback()
    handle = _rollback.set(receipt)
    try:
        result = agent._compress_context(messages, system, **kwargs)
    finally:
        _rollback.reset(handle)
    if receipt.generation is None or agent._interrupt_requested or prefix_aborted():
        return result

    def still_owner():
        # A new entry claim alone is harmless. Only a new working generation
        # supersedes the snapshot. Report that separately from a local no-op.
        if agent.context_compressor is compressor and _working_attempt_is_current(compressor, receipt.generation):
            return True
        abort_prefix()
        return False

    if not still_owner() or result[0] is not messages:
        return result
    # A winner can also slip in after this check. Revalidate under the new
    # lease, before adoption or summary dispatch publishes a working marker.
    kwargs["snapshot_is_current"] = still_owner
    kwargs["bypass_cooldown"] = True
    return agent._compress_context(messages, system, **kwargs)


def abort_prefix() -> None:
    if (receipt := _explicit_overflow.get()) is not None:
        receipt.set()


def prefix_aborted() -> bool:
    receipt = _explicit_overflow.get()
    return receipt is not None and receipt.is_set()


@contextmanager
def provider_rejection(error):
    """The classifier also routes heuristic disconnects into local recovery."""
    from agent.error_classifier import _CONTEXT_OVERFLOW_ERROR_CODES, _explicit_error_code_field

    body = getattr(error, "body", None)
    code = getattr(error, "code", None) or (_explicit_error_code_field(body) if isinstance(body, dict) else "")
    handle = _explicit_overflow.set(Event() if str(code).lower() in _CONTEXT_OVERFLOW_ERROR_CODES else None)
    try:
        yield
    finally:
        _explicit_overflow.reset(handle)


def _closed_boundaries(rows: list, root: int) -> list[int]:
    from agent.compaction.assembly import _closes_turn

    cuts = []
    pending = set()
    for i, row in enumerate(rows[:root]):
        role = row.get("role")
        if role == "tool":
            key = row.get("tool_call_id")
            if key not in pending:
                return []
            pending.remove(key)
        elif pending:
            return []
        elif role == "assistant":
            if calls := row.get("tool_calls"):
                pending = {call.get("id") for call in calls}
                if not all(pending) or len(pending) != len(calls):
                    return []
            elif (_closes_turn(row) and rows[i + 1].get("role") == "user"
                  and rows[i + 1].get("display_kind") != STEER_DISPLAY_KIND):
                cuts.append(i + 1)
    return cuts if not pending else []


def _eligible(agent, seed, pressure):
    from agent.compaction.context_accounting import is_fallback_context_length
    from hermes_cli.middleware import llm_execution_middleware_active

    compressor = agent.context_compressor
    if not automatic(agent, compressor) or not agent.session_id:
        return False
    reason = seed.get("trigger_source")
    if reason == "overflow":
        if (seed.get("overflow_reason") != "context_overflow" or not _explicit_overflow.get()
                or getattr(agent, "_current_streamed_assistant_text", "")):
            return False
    elif (reason not in ("turn_start_threshold", "pre_api", "post_tool")
          or type(pressure) is not int or pressure <= 0 or fits(agent, pressure)):
        return False
    window = compressor.context_length
    return (type(window) is int and window > 0 and not llm_execution_middleware_active()
            and not is_fallback_context_length(window, model=agent.model, base_url=agent.base_url))


def _fit(agent, adapter, wire, *, replay=False):
    from agent.prompt_cache_lifecycle.miss import sent_body
    from agent.turn_api_request import _output_reserve

    body = sent_body(wire)
    cost = wire_tokens(body)
    opaque = adapter.wire_reserve(body) if adapter.wire_reserve else 0
    if replay:
        opaque = max(opaque, adapter.opaque_reserve)
    return cost > 0 and fits(agent, cost + opaque, _output_reserve(agent, wire))


def _select(agent, adapter, rows, cuts):
    # Try the whole history first, then binary-search completed turns.
    # The operation itself is never used as a size probe.
    lo, hi, best = 0, len(cuts), None
    index = hi - 1
    while lo < hi:
        cut = cuts[index]
        wire = adapter.build(rows[:cut], True)
        if _fit(agent, adapter, wire):
            best = cut, wire
            lo = index + 1
        else:
            hi = index
        index = (lo + hi) // 2
    return best


@dataclass(frozen=True, repr=False)
class PrefixProof:
    """Evidence owned by one summary attempt, never by a session or a row."""

    generation: int
    token: str
    candidate: list
    snapshot: list
    before: int
    after: int
    discard: Callable[[list], list]

    def matches(self, generation, candidate):
        return (generation == self.generation and current_turn_token() == self.token
                and self.candidate is candidate and candidate == self.snapshot
                and 0 < self.after < self.before)

    def publish(self, agent):
        # A failed persistence transaction must not grant retry credit.
        agent._prefix_discard = self.discard
        agent._prefix_before_cost = self.before
        agent._prefix_result_token = self.token


def _attempt(agent, rows, root, factory, system, check, generation):
    from agent.compaction.turn.replay import recovery_projection
    from agent.prompt_cache_lifecycle.miss import sent_body

    adapter = factory(agent, system)
    cuts = _closed_boundaries(rows, root)
    if not adapter or not cuts:
        return None
    projected = recovery_projection(agent, rows)
    original_cost = wire_tokens(sent_body(adapter.build(projected, False)))
    selected = _select(agent, adapter, projected, cuts)
    if selected is None:
        return None
    cut, wire = selected
    if not _fit(agent, adapter, adapter.build(projected[cut:], False), replay=True):
        return None  # even the unchanged suffix alone would not fit
    check()
    replacement = adapter.compact(copy.deepcopy(rows[:cut]), wire)
    check()
    if not replacement or len(replacement) != cut or replacement == rows[:cut]:
        return None
    # A checkpoint is metadata, never a replacement for the durable text.
    protected = ("role", "content", "message_uid", "tool_calls", "tool_call_id", "display_kind", "api_content")
    for original, updated in zip(rows, replacement):
        if any(original.get(k) != updated.get(k) for k in protected):
            return None
    candidate = replacement + rows[cut:]
    replay = adapter.build(recovery_projection(agent, candidate), False)
    if not _fit(agent, adapter, replay, replay=True) or not adapter.verifies(replacement, sent_body(replay)):
        return None
    replay_cost = wire_tokens(sent_body(replay))
    if not 0 < replay_cost < original_cost:
        return None  # fitting alone is not progress (not even without SQLite)
    return PrefixProof(generation, current_turn_token(), candidate, copy.deepcopy(candidate),
                       original_cost, replay_cost, adapter.discard)


def try_prefix(agent, rows, system, attempt, pressure):
    from agent.auxiliary_client import AuxiliaryExplicitCancellation, _aux_interrupt_cancel_requested
    from agent.compaction.attempt import _raise_if_stale_attempt
    from agent.compaction.replay import carrier

    seed = attempt.seed
    token = current_turn_token()
    if (not token or token != getattr(agent, "_current_turn_token", None)
            or token == getattr(agent, "_prefix_attempt_token", None) or not _eligible(agent, seed, pressure)):
        return None
    compact = capabilities(agent).prefix
    if compact is None:
        return None
    root = turn_row_index(rows, agent._current_turn_message_uid)
    if root <= 0 or row_provenance_tag(rows[root]) != "user" or carrier(rows[root]):
        return None
    if seed["trigger_source"] == "overflow" and any(row.get("role") != "user" for row in rows[root + 1:]):
        return None  # never retry a turn with possible tool effects
    compressor = agent.context_compressor
    client = agent.client

    def destination():
        return (agent.session_id, route_visit(agent), agent.model, agent.base_url, agent.provider,
                agent.api_mode, str(getattr(client, "base_url", "")), agent._current_turn_message_uid)

    route = destination()

    def check():
        try:
            _raise_if_stale_attempt(compressor)
            if (_aux_interrupt_cancel_requested() or agent._interrupt_requested or agent.client is not client
                    or token != agent._current_turn_token or agent.context_compressor is not compressor
                    or route != destination()):
                raise AuxiliaryExplicitCancellation()
        except AuxiliaryExplicitCancellation:
            abort_prefix()
            raise

    agent._prefix_attempt_token = token
    check()
    try:
        result = _attempt(agent, rows, root, compact, system, check, attempt.generation)
    except AuxiliaryExplicitCancellation:
        raise
    except Exception as exc:  # health: allow BLE001 -- SDK errors can embed private request bodies; log type only
        logger.info("Prefix compaction unavailable: %s", type(exc).__name__)
        return None
    finally:
        check()
    if result is None:
        return None
    from agent.compaction.turn.provider import mark_checkpoint

    mark_checkpoint(compressor, pending=True)
    attempt.prefix_proof = result
    return result.candidate


def prefix_result(agent):
    token = current_turn_token()
    return bool(token and token == getattr(agent, "_prefix_result_token", None))


def checkpoint_credit(agent, previous_token, before, after) -> int:
    """Refund one local pass only when a new provider checkpoint committed."""
    return int(before is not after and prefix_result(agent)
               and agent._prefix_result_token != previous_token)


def check_rebuilt(agent, rows, kwargs, original):
    """Revalidate the actual request including reattached steers and middleware."""
    from agent.compaction.turn.replay import PlaintextPressure
    from agent.prompt_cache_lifecycle.miss import sent_body

    factory = capabilities(agent).prefix
    adapter = factory(agent, "") if factory else None
    body = sent_body(kwargs)
    before = sent_body(original)
    if (not adapter or any(body.get(k) != before.get(k) for k in ("messages", "input"))
            or wire_tokens(body) >= agent._prefix_before_cost
            or not _fit(agent, adapter, kwargs, replay=True) or not adapter.verifies(rows, body)):
        raise PlaintextPressure(agent.context_compressor.context_length)


def local_source(agent, rows):
    """A retry after failed checkpoint replay must summarize the plaintext."""
    if prefix_result(agent):
        agent._prefix_result_token = None
        return agent._prefix_discard(rows)
    return rows
