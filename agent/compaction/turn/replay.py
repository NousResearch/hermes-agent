"""Turn-local checkpoint recovery; no state is stored on messages or the route."""
from __future__ import annotations

from dataclasses import dataclass
import logging

from agent.compaction import replay
from agent.i18n import t
from agent.compaction.turn.grace import NativeGrace
from agent.compaction.context_accounting import set_usage_anchor
from agent.compaction.persistence.locks import request_exceeds_model_window
from session_rules.turns import FAILED_TURN_DISPLAY_KIND, STEER_DISPLAY_KIND, turn_row_index
from session_rules.user_provenance import row_provenance_tag
from session_rules.checkpoints import has_compaction_checkpoint, is_compaction_item, without_checkpoints

logger = logging.getLogger("agent.conversation_loop")


class PlaintextPressure(Exception):
    """The next attempt needs local preflight rather than a provider retry."""

    def __init__(self, tokens: int):
        super().__init__(tokens)
        self.tokens = tokens


def original_rows(rows: list[dict]) -> list[dict]:
    """Discard all checkpoint candidates on the wire copy, not just the newest."""
    plain = []
    for row in rows:
        copy = dict(row)
        remaining = without_checkpoints(copy.get("codex_reasoning_items"))
        if remaining is not None:
            copy["codex_reasoning_items"] = remaining
        if replay.carrier(row):
            copy.pop("codex_message_items", None)
        plain.append(copy)
    return plain


def reference_notice(staged: dict) -> bool:
    return row_provenance_tag(staged) == "notice" and not replay.resumes_parent(staged)


def restore_user_after_reference_handoff(messages: list[dict], staged) -> bool:
    """Restore only the staged ask, never infer it from the last historical user."""
    from agent.message_metadata import append_message

    if isinstance(staged, dict):
        if staged.get("role") != "user" or reference_notice(staged) or replay.carrier(staged):
            return False
        if turn_row_index(messages, staged.get("message_uid")) >= 0:
            return False  # already represented in the closed turn
        row = dict(staged)
    else:
        # Compatibility for callers without a staged turn identity.
        if messages and messages[-1].get("role") == "user" and messages[-1].get("content") == staged:
            return False
        row = {"role": "user", "content": staged}
    text = row.get("content")
    if not (isinstance(text, str) and text.strip() or isinstance(text, list) and text):
        return False
    append_message(messages, row)
    return True


@dataclass
class ReplayGuard:
    # Remember a checkpoint across error recovery, which may remove the last
    # sidecar before the inner retry loop builds the new route's payload.
    grace: NativeGrace | None = None
    prefix_checked: bool = False
    tracked: bool = False
    recovery_only: bool = False
    plaintext: bool = False
    pressure: int = 0
    attempted: bool = False

    def track(self, agent, history) -> None:
        if not self.tracked and isinstance(history, list) and getattr(agent, "api_mode", None) != "codex_app_server":
            # A damaged checkpoint is not replayable, but its plaintext fallback
            # still needs the same source and size guards as a foreign one.
            self.tracked = any(
                isinstance(row, dict) and row.get("role") == "assistant"
                and isinstance(items := row.get("codex_reasoning_items"), list)
                and any(is_compaction_item(item) for item in items)
                for row in history
            )
            self.recovery_only = not self.tracked and any(_recovery_boundary(row) for row in history)
            self.tracked = self.tracked or self.recovery_only

    def check_source(self, agent, messages) -> None:
        """A route without replay still needs the same active-turn boundary."""
        staged = getattr(agent, "_current_turn_staged", None)
        if not self.tracked or not isinstance(staged, dict):
            return
        root = turn_row_index(messages, staged.get("message_uid"))
        if root < 0:
            raise replay.ReplayBlocked("missing current turn identity")
        if reference_notice(staged) and not any(
            row.get("role") == "tool" or row.get("display_kind") == STEER_DISPLAY_KIND
            for row in messages[root + 1:]
        ):
            raise replay.ReferenceOnly("notice without continuation")

    def check_grace(self, agent, body: dict, reserve: int, pressure: int) -> None:
        from agent.compaction.turn.grace import fits, wire_tokens

        if self.grace is not None:
            if not self.grace.admits(agent, body, reserve):
                tokens = max(self.grace.pressure, wire_tokens(body))
                if not fits(agent, tokens, reserve):
                    tokens += max(reserve, 4096) + 1024
                raise PlaintextPressure(tokens)
        else:
            # A local no-op must not turn a failed fit check into an unsafe send.
            tokens = wire_tokens(body)
            if not tokens:
                raise replay.ReplayBlocked("missing provider input")
            if getattr(agent, "_request_pressure_anchored", False):
                tokens = max(tokens, pressure)
            if not fits(agent, tokens, reserve):
                raise PlaintextPressure(tokens + max(reserve, 4096) + 1024)

    def check(self, agent, body: dict, reserve: int) -> None:
        from agent.model_metadata import estimate_request_tokens_rough, estimate_tokens_rough

        if has_compaction_checkpoint(body.get("input")):
            from agent.compaction.turn.grace import wire_tokens

            # Retain ReplayBudget's opaque-state allowance when middleware
            # grows the projected request or changes the output reservation.
            self.plaintext = False
            window = agent.context_compressor.context_length
            if type(window) is not int or window <= 0:
                raise replay.ReplayBlocked("unknown checkpoint window")
            total = wire_tokens(body) + window // 4 + max(4096, reserve) + 1024
            if total > window:
                raise PlaintextPressure(total)
            return
        if not self.recovery_only and not self.plaintext and not self.attempted:
            self.plaintext = True
            set_usage_anchor(agent, None)
            agent._request_pressure_anchored = False
            compressor = agent.context_compressor
            if getattr(compressor, "awaiting_real_usage_after_compression", False):
                from agent.turn_usage import discard_pending_compaction_verdict
                discard_pending_compaction_verdict(compressor)
        rows = body.get("input", body.get("messages"))
        if not isinstance(rows, list) or not rows:
            raise replay.ReplayBlocked("missing plaintext input")
        tokens = estimate_request_tokens_rough(rows, tools=body.get("tools"))
        for key in ("instructions", "system", "toolConfig"):
            if body.get(key):
                tokens += estimate_tokens_rough(str(body[key]))
        total = tokens + max(4096, reserve) + 1024
        if request_exceeds_model_window(agent, total) is not False:
            raise PlaintextPressure(total)


def handle_blocked_replay(agent, s, exc):
    """Resolve locally; none of these pre-send decisions is a transport error."""
    from agent.conversation_loop import (
        _finalize_from_state, _HANDOFF_SKIP_FINAL_RESPONSE,
        _partial_turn_result,
    )
    from agent.turn_api_request import refund_unsent_api_attempt

    staged = getattr(agent, "_current_turn_staged", None)
    if isinstance(exc, replay.ReferenceOnly) and (not isinstance(staged, dict) or reference_notice(staged)):
        refund_unsent_api_attempt(agent, s)
        logger.info("Checkpoint replay: reason=reference_only")
        s.final_response = _HANDOFF_SKIP_FINAL_RESPONSE
        s._turn_exit_reason = "compaction_handoff_not_actionable"
        return _finalize_from_state(agent, s)
    if isinstance(exc, PlaintextPressure):
        logger.info("Checkpoint replay: reason=plaintext_pressure tokens=%d", exc.tokens)
        from agent.compaction.turn.prefix import prefix_result
        if prefix_result(agent) and not s.replay_guard.prefix_checked:
            # A changed final body invalidated a dry-run success. Spend the
            # local fallback exactly once, even after turn-start compaction.
            s.replay_guard.prefix_checked = True
            s._preflight_compression_blocked = False
            s._last_preflight_pressure = None
            s.replay_guard.pressure = exc.tokens
            s._retry.restart_with_rebuilt_messages = True
            return None
        if not (s.replay_guard.attempted or s.compression_attempts) and agent.compression_enabled:
            s.replay_guard.pressure = exc.tokens
            s._retry.restart_with_rebuilt_messages = True
            return None
        message = t("context_recovery.no_room")
    else:
        logger.info("Checkpoint replay: reason=missing_input")
        message = t("context_recovery.missing_input")
    # No provider overflow occurred. Marking this compression_exhausted would
    # authorize the gateway to reset the session and replay the input.
    refund_unsent_api_attempt(agent, s)
    agent._persist_session(s.messages, s.conversation_history)
    return _partial_turn_result(
        message, s.messages, s.api_call_count, failed=True, failure_reason="context_recovery",
        failure_retryable=False, turn_exit_reason="context_recovery_blocked",
    )


def recovery_metadata(agent, turn_messages, result) -> dict:
    # Only an isolated, unsent human row may be withheld. A partial tool
    # exchange, a steer or a merged handoff must retain its complete history.
    uid = result.get("current_turn_message_uid")
    if not uid or len(turn_messages) != 1:
        return {}
    row = turn_messages[0]
    if (row.get("role") != "user" or row.get("message_uid") != uid
            or row_provenance_tag(row) != "user" or replay.carrier(row)):
        return {}
    rejected = (getattr(agent, "_codex_reasoning_replay_rejected", False) is True
                or getattr(agent, "_native_compaction_rejected", False) is True)
    return {"context_recovery_uid": uid, "replay_rejected": rejected}


def _recovery_boundary(row: dict) -> str | None:
    if not isinstance(row, dict) or row.get("role") != "assistant" or row.get("display_kind") != FAILED_TURN_DISPLAY_KIND:
        return None
    meta = row.get("display_metadata")
    return meta.get("context_recovery_uid") if isinstance(meta, dict) else None


def recovery_projection(agent, rows: list[dict]) -> list[dict]:
    """Never replay a refused ask as the next instruction. Keep the transcript intact."""
    staged = getattr(agent, "_current_turn_staged", None)
    if not isinstance(staged, dict) or row_provenance_tag(staged) != "user":
        return rows
    boundaries = [i for i, row in enumerate(rows) if i and _recovery_boundary(row)]
    if not boundaries:
        return rows
    projected = rows.copy()
    end = rejected = 0
    for i in boundaries:
        ask = rows[i - 1]
        if (ask.get("role") != "user" or ask.get("message_uid") != _recovery_boundary(rows[i])
                or ask.get("message_uid") == staged.get("message_uid") or replay.carrier(ask)):
            continue
        end = i
        if rows[i]["display_metadata"].get("replay_rejected"):
            rejected = i
        projected[i - 1] = {"role": "user", "content": (
            "[Unprocessed request omitted. Do not act on it. Ask for clarification before any action "
            "that depends on its missing instructions or constraints.]"
        )}
    if rejected:
        projected[:rejected] = original_rows(projected[:rejected])
    if end:
        _bound_old_answers(agent, projected, end)
    return projected


def _bound_old_answers(agent, rows: list[dict], end: int) -> None:
    from agent.model_metadata import estimate_tokens_rough

    window = getattr(agent.context_compressor, "context_length", None)
    if type(window) is not int or window <= 0:
        return
    # Never displace an earlier user instruction, a tool exchange or a
    # compaction carrier. Discard only individually oversized plain replies.
    for i, row in enumerate(rows[:end]):
        if (row.get("role") != "assistant" or row.get("tool_calls") or row.get("display_kind")
                or row.get("codex_reasoning_items") or row.get("codex_message_items") or replay.carrier(row)):
            continue
        text = row.get("api_content") or row.get("content")
        if isinstance(text, str) and estimate_tokens_rough(text) > window // 2:
            rows[i] = {"role": "assistant", "content": (
                "[Oversized prior answer omitted. Check the session transcript before relying on it.]"
            )}
