"""Responses encrypted fields are opaque context, never truncatable text."""

import re
from typing import Any

from agent.retry_utils import _from_cause_chain

# Provider field limit in characters, unrelated to the model's token window.
MAX_ENCRYPTED_CONTENT_CHARS = 20_971_520


def has_oversized_latest_checkpoint(agent: Any, messages: Any) -> bool:
    """Check only checkpoints selected by the current request's replay policy.

    Reuse native eligibility, issuer filtering, deduplication and newest-checkpoint
    pruning before compression can replace context needed for an actual replay.
    Ineligible routes retain their existing omission/no-pruning behavior.
    """
    if getattr(agent, "api_mode", None) != "codex_responses" or not isinstance(messages, list):
        return False

    def oversized(item):
        return (isinstance(item, dict) and item.get("type") == "compaction"
                and isinstance(item.get("encrypted_content"), str)
                and len(item["encrypted_content"]) > MAX_ENCRYPTED_CONTENT_CHARS)

    # Avoid a second wire conversion on normal turns.
    if not any(oversized(item) for row in messages if isinstance(row, dict)
               if isinstance(items := row.get("codex_reasoning_items"), list) for item in items):
        return False
    from agent.codex_responses_adapter import native_replay_route, native_responses_replay_items

    selected = native_responses_replay_items(native_replay_route(agent), messages)
    return any(oversized(item) for item in selected or [])


class EncryptedContentTooLarge(ValueError):
    """Replay cannot proceed safely; the retained context must remain intact."""


class OversizedCheckpointAtTurnStart(Exception):
    """Keep the canonical history selected by session recovery, without staging new input."""

    def __init__(self, history):
        super().__init__("The selected checkpoint exceeds the provider's field limit.")
        self.history = history


def check_turn_checkpoint(agent: Any, history: Any) -> None:
    if has_oversized_latest_checkpoint(agent, history):
        raise OversizedCheckpointAtTurnStart(history)


def validate_encrypted_fields(items: Any, *, source: str = "input") -> None:
    """Check selected wire items and replacement checkpoints before they displace usable context."""
    if not isinstance(items, list):
        return
    for index, item in enumerate(items):
        if not isinstance(item, dict) or item.get("type") not in ("compaction", "reasoning"):
            continue
        encrypted = item.get("encrypted_content")
        if isinstance(encrypted, str) and len(encrypted) > MAX_ENCRYPTED_CONTENT_CHARS:
            raise EncryptedContentTooLarge(
                f"Responses {source}[{index}].encrypted_content ({item['type']}, {len(encrypted)} chars) "
                f"exceeds the {MAX_ENCRYPTED_CONTENT_CHARS}-character limit. "
                "Encrypted context cannot be truncated or silently removed."
            )


def encrypted_field_refused(error: Exception) -> bool:
    from agent.error_classifier import _extract_error_body, _extract_status_code

    return is_encrypted_content_limit_error(error, _extract_status_code(error), _extract_error_body(error))


def raise_for_encrypted_field_limit(error: Exception) -> None:
    """Never let a field rejection trigger local summarization of the retained checkpoint."""
    if isinstance(error, EncryptedContentTooLarge):
        raise error
    if encrypted_field_refused(error):
        raise EncryptedContentTooLarge("Responses encrypted_content exceeds the provider's field limit.") from None


def is_encrypted_content_limit_error(error: Exception, status: int | None, body: dict) -> bool:
    """Only a local guard or an exact provider field error, never message prose."""
    if _from_cause_chain(error, lambda exc: True if isinstance(exc, EncryptedContentTooLarge) else None, False):
        return True
    detail = body.get("error", body)
    return (status == 400 and isinstance(detail, dict) and detail.get("code") == "string_above_max_length"
            and isinstance(detail.get("param"), str)
            and re.fullmatch(r"input\[\d+\]\.encrypted_content", detail["param"]) is not None)


def encrypted_content_limit_result(agent: Any, messages: Any, api_calls: int) -> dict[str, Any]:
    summary = (
        "Cannot continue: Responses encrypted_content exceeds the provider's character limit. "
        "Hermes stopped without removing or truncating encrypted context. "
        "Start a new session with the context you need."
    )
    agent._flush_status_buffer()
    agent._emit_status(summary)
    return {
        "final_response": summary, "messages": messages, "api_calls": api_calls,
        "completed": False, "failed": True, "error": summary,
        "failure_reason": "encrypted_content_too_large", "failure_retryable": False,
    }
