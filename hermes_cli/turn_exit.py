"""Turn-result exit policy shared by CLI views and authority-owned workers.

Worker identity is supplied by the caller, not inferred from a daemon's environment.
"""

# Provider walls do not spend a Kanban task's retry budget.
TRANSIENT_PROVIDER_REASONS = frozenset({
    "rate_limit", "upstream_rate_limit", "billing", "overloaded", "server_error", "timeout",
})
# These failures need an operator change; the dispatcher parks the task immediately.
TERMINAL_PROVIDER_REASONS = frozenset({
    "auth", "auth_permanent", "model_not_found", "ssl_cert_verification", "upstream_blocked",
})
# Consent refusal detection (#160963 review round 1): the gate's OWN return text is the
# authority. ``turn_finalizer`` stamps ``consent_refused`` on the turn result from the
# turn's gate-refused tool results (``make_tool_result_message`` classifies them, anchored
# on ``BLOCKED`` + ``NOT consented`` — every approval/protected-write gate emits both), so
# a headless worker that hit a gate is booked ``needs_input`` whether the turn failed or
# completed past the refusal, and model prose can never spoof it (prose is never a tool
# result). The prose fallback below covers a refusal whose result message was dropped
# (interrupt projections): only on a genuinely failed turn, and only on the anchor phrase
# every gate emits.


def turn_exit_code(
    result, *, kanban_worker: bool, credentials_rate_limited: bool = False,
    credentials_terminal: bool = False,
    transient_reasons=TRANSIENT_PROVIDER_REASONS, terminal_reasons=TERMINAL_PROVIDER_REASONS,
) -> int:
    """Preserve completion, interruption and retryable/terminal provider outcomes."""
    if not isinstance(result, dict):
        if credentials_rate_limited and kanban_worker:
            from hermes_cli.kanban_db import KANBAN_RATE_LIMIT_EXIT_CODE
            return KANBAN_RATE_LIMIT_EXIT_CODE
        if credentials_terminal and kanban_worker:
            from hermes_cli.kanban_db import KANBAN_TERMINAL_PROVIDER_EXIT_CODE
            return KANBAN_TERMINAL_PROVIDER_EXIT_CODE
        return 1
    if result.get("interrupted"):
        return 130
    if kanban_worker:
        # Provider walls keep their old gate (failed/partial/completed=False turns only):
        # a completed turn with a stale ``failure_reason`` still exits 0 (round-2 review).
        failed_turn = bool(result.get("failed") or result.get("partial")
                           or result.get("completed") is False)
        reason = result.get("failure_reason")
        if failed_turn and reason in transient_reasons:
            from hermes_cli.kanban_db import KANBAN_RATE_LIMIT_EXIT_CODE
            return KANBAN_RATE_LIMIT_EXIT_CODE
        if failed_turn and reason in terminal_reasons:
            from hermes_cli.kanban_db import KANBAN_TERMINAL_PROVIDER_EXIT_CODE
            return KANBAN_TERMINAL_PROVIDER_EXIT_CODE
        # Consent refusal: a headless worker cannot answer an approval prompt or a
        # protected-write gate. Deterministic and human-resolvable — book
        # ``needs_input``, never a clean exit or a crash, whether the turn failed
        # or completed past the refusal (the gate forbids another path, so a
        # "completed" turn after a refusal still owes the human an answer). Evaluated
        # AFTER the walls: a failed turn on a quota wall requeues even when a refusal
        # happened earlier in the turn.
        if result.get("consent_refused") or (
                result.get("failed")
                and "NOT consented" in str(result.get("final_response") or "")):
            from hermes_cli.kanban_db import KANBAN_NEEDS_INPUT_EXIT_CODE
            return KANBAN_NEEDS_INPUT_EXIT_CODE
    if not (result.get("failed") or result.get("partial") or result.get("completed") is False):
        return 0
    return 1


def credential_failure_flags(exc) -> dict:
    """``turn_exit_code`` credential kwargs for an exception raised before any turn result exists.

    Same predicates as the one-shot CLI's ``_ensure_runtime_credentials``: a quota/rate-limit
    ``AuthError`` is transient, only an explicit re-authentication requirement is terminal. The
    cause chain is walked because agent construction wraps the resolver's error."""
    from hermes_cli.auth import AuthError, is_rate_limited_auth_error
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, AuthError):
            return {"credentials_rate_limited": is_rate_limited_auth_error(exc),
                    "credentials_terminal": bool(exc.relogin_required)}
        exc = exc.__cause__ or exc.__context__
    return {}
