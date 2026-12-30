"""User-facing copy and ``failure_reason`` stamping for terminal failed-turn results.

Every terminal result dict the turn loop returns must carry ``failure_reason`` (a
``FailoverReason`` value or one of :data:`SITE_FAILURE_CODES`) and ``failure_retryable`` so
``agent/error_surface.py`` yields a specific descriptor instead of ``unknown``. The copy
tables here say WHAT happened and WHAT TO DO in plain words; raw provider detail rides a
trailing "Provider said:" / "Details:" line.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, Literal, NamedTuple, Optional, Tuple

from agent.error_classifier import FailoverReason
from agent.stream_max_lifetime import StreamLifetimeExceeded
from hermes_constants import display_hermes_home
from persistence.conversation.messages import (
    CONTENT_REFUSED_DISPLAY_KIND, CONTENT_REFUSED_METADATA_KEY, CONTENT_REFUSED_NOTICE,
)
from session_rules.turns import FAILED_TURN_DISPLAY_KIND, PARTIAL_FAILED_TURN_NOTICE

# Failure codes minted by loop sites that are not provider verdicts (see module docstring).
SITE_FAILURE_CODES = frozenset({
    "context_overflow", "truncated", "invalid_response", "empty_response", "loop_error",
    "interpreter_shutdown", "session_busy", "gateway_connection", "host_error",
    "malformed_tool_call",
})


def launch_credentials_copy(error: Any) -> str:
    """The refusal for a session whose own launch/route API key changed or is gone (``AuthorityRefusal``
    or an RPC refusal carrying ``field``/``detail``). A session never sends a different key than it
    started with, so /retry repeats the refusal: the copy names /new on every surface."""
    from agent.i18n import t

    data = getattr(error, "data", None)
    data = data if isinstance(data, dict) else {}
    field = getattr(error, "field", None) or data.get("field")
    detail = getattr(error, "detail", None) or data.get("detail")
    named = f" ({field}: {detail or 'unavailable'})" if field else ""
    text = t("gateway.errors.launch_credentials_unavailable", detail=named)
    # The raw code + field stay greppable for bug reports and log matching (untranslated, last line).
    return f"{text}\n\nDetails: launch_credentials_unavailable{named}" if field else text


def stamp_failure(result: dict[str, Any], reason: str, retryable: bool) -> dict[str, Any]:
    """Stamp the UI verdict fields on a terminal result (in place; returns it)."""
    result["failure_reason"] = reason
    result["failure_retryable"] = bool(retryable)
    return result


# ---- failed-turn transcript boundary ----------------------------------------------------------
# The Hermes-authored assistant row that closes a durable turn which ended without one. A
# transcript boundary, NOT the model's answer: no provider/model error or refusal detail is
# ever interpolated (that rides ``final_response``). Owned here so the core closer
# (``agent/conversation_loop.py::run_conversation``) and the gateway's own writer
# (``gateway/run_turn.py::_hmwa_close_failed_turn``) say the same thing.

FAILED_TURN_NOTICE = (
    "Your request was not processed. Send it again if you still want me to carry it out."
)
# A turn no person sent (a cron run, a process completion, a webhook delivery) lost across a gateway
# restart, or fenced inside the running owner (a lost managed worker): it settles interrupted and is
# never re-run, so nobody is asked to resend it (#134889 GW-10). Neutral: not every path restarted.
AUTOMATION_INTERRUPTED_NOTICE = (
    "An automated delivery was interrupted and was not run again. Some "
    "actions may already have run; verify their effects."
)
# A person's chat message (Telegram, Discord, Slack, ...) whose turn was lost, across an unclean restart
# or inside the running owner (a lost managed worker): it settles interrupted, is never re-run, and the
# chat is told so and keeps going (#164405). Names no cause: the settlement does not know which it was.
LOST_CHAT_TURN_NOTICE = (
    "An earlier request in this chat was interrupted before Hermes finished it. It will not be run "
    "again. It may have partly run: check what it did before you send it again. The conversation is "
    "not paused, so your next message runs normally."
)
# The wording stored before the notice stopped blaming a restart; matched on read, never written.
_STORED_LOST_CHAT_TURN_NOTICE = (
    "Hermes restarted before it finished your last message, so that request was stopped and will "
    "not be run again. It may have partly run: check what it did before you send it again. The "
    "conversation is not paused, so your next message runs normally."
)


# ---- safety-refused turn, retained for display only -------------------------------------------
# A content-policy refusal is deterministic for the unchanged conversation (the filter judges the
# whole thread), so the whole refused turn leaves the MODEL's context — otherwise every later
# message re-trips the filter and the chat locks (the "stuck session" report). But the user keeps
# SEEING their message: the user row is retained in the DISPLAY projection (never the model read)
# and tagged with this display_kind, while the raw tool rounds + refusal detail collapse into
# CONTENT_REFUSED_NOTICE. Rendered cross-surface (Desktop, CLI/TUI, ACP) as a greyed block.
# The kind, the notice and the display_metadata key are the stored row shape the store's retention
# and open-time repair write, so they are defined once, in the transcript contract (imported above).


def untyped_failed_turn_display_kind(role: Any, content: Any) -> Optional[str]:
    """``FAILED_TURN_DISPLAY_KIND`` for a boundary row persisted before the closers typed it
    (exact notice text, so a real reply quoting it stays a reply); read-side only."""
    if role == "assistant" and isinstance(content, str) and content.strip() in (
        FAILED_TURN_NOTICE, PARTIAL_FAILED_TURN_NOTICE, AUTOMATION_INTERRUPTED_NOTICE, LOST_CHAT_TURN_NOTICE,
        _STORED_LOST_CHAT_TURN_NOTICE,
    ):
        return FAILED_TURN_DISPLAY_KIND
    return None


def shown_failed_turn(row: dict[str, Any]) -> dict[str, Any]:
    """*row*, a stored transcript row, as a client may read it. A failed turn keeps the provider's error in up to
    three places of its display metadata, and rows stored by older versions still hold credentials there: a copy
    with all three masked. Any other row is returned as it is; the stored row is never changed."""
    from agent.redact import redact_for_egress

    kind = row.get("display_kind") or untyped_failed_turn_display_kind(row.get("role"), row.get("content"))
    if kind != FAILED_TURN_DISPLAY_KIND or not isinstance(metadata := row.get("display_metadata"), dict):
        return row

    def masked(fields: dict[str, Any], key: str) -> dict[str, Any]:
        if not fields.get(key):
            return fields
        return {**fields, key: redact_for_egress(fields[key], urls=True, keep_phone_numbers=True)}

    metadata = masked(metadata, "error")
    if isinstance(surface := metadata.get("error_surface"), dict):
        surface = masked(surface, "message")
        if isinstance(limit := surface.get("usage_limit"), dict):
            surface = {**surface, "usage_limit": masked(limit, "message")}
        metadata = {**metadata, "error_surface": surface}
    return {**row, "display_metadata": metadata}


def failed_turn_notice(turn_messages: Any) -> str:
    """Boundary copy for a failed turn: never claim "not processed" when a tool may have run."""
    for row in turn_messages or ():
        if isinstance(row, dict) and (
            row.get("role") == "tool" or (row.get("role") == "assistant" and row.get("tool_calls"))
        ):
            return PARTIAL_FAILED_TURN_NOTICE
    return FAILED_TURN_NOTICE


def provider_label_for(provider: Any) -> str:
    """Human-friendly provider name for chat copy (``"OpenRouter"``, ``"Nous Portal"``…)."""
    from hermes_cli.models import provider_label

    return provider_label(str(provider or ""))


# ---- turn_exit_reason → failure verdict (finalize_turn stamps these) --------------------------

class ExitFailure(NamedTuple):
    """Verdict for a loop exit. ``fails_turn`` False = advisory: the descriptor fields are
    stamped so Desktop/TUI show a specific code, but ``failed``/``completed`` keep the values
    the loop chose — cron silence, the kanban dispatcher breaker and gateway transcript
    persistence all key on ``failed`` and must not change because a code was added."""

    reason: str
    retryable: bool
    fails_turn: bool = True


# (exit-reason prefix, failure_reason, retryable, fails_turn). Prefix match: several reasons
# carry a parenthesised detail (``local_processing_error(...)``).
_EXIT_REASON_FAILURES: tuple[tuple[str, str, bool, bool], ...] = (
    # Advisory: the reasoning-only text may literally be the answer, and cron stays silent.
    ("empty_response_exhausted", "empty_response", True, False),
    ("all_retries_exhausted_no_response", FailoverReason.server_error.value, True, True),
    # #55316/#54756: the loop stopped on a tool tail with no follow-up text; the
    # finalizer synthesizes the visible close and fails the turn.
    ("pending_tool_result", "loop_error", True, True),
    ("interpreter_shutdown", "interpreter_shutdown", False, True),
    # Advisory: a deterministic local bug is not a task failure for the kanban breaker.
    ("local_processing_error", "loop_error", False, False),
    ("repeated_outer_errors", "loop_error", True, True),
    ("error_near_max_iterations", "loop_error", True, True),
    ("context_compression_timeout", "context_overflow", False, True),
    ("context_compression_exhausted", "context_overflow", False, True),
    ("ollama_runtime_context_too_small", "context_overflow", False, True),
    # Advisory: the loop ends these as an incomplete (not failed) turn with an explainer.
    ("redirect_restart_limit_exceeded", "loop_error", True, False),
    ("rebuilt_restart_limit_exceeded", "loop_error", True, False),
)


# Provider error code carried inside an HTTP-200 body → classifier reason.
_INVALID_RESPONSE_CODES: dict[int, str] = {
    429: FailoverReason.rate_limit.value,
    500: FailoverReason.server_error.value, 502: FailoverReason.server_error.value,
    503: FailoverReason.overloaded.value, 529: FailoverReason.overloaded.value,
    504: FailoverReason.timeout.value, 524: FailoverReason.timeout.value,
}


def invalid_response_failure_reason(response: Any) -> str:
    """``failure_reason`` for an empty/malformed HTTP-200 body: the embedded provider error
    code when there is one (so the desktop shows Retry + Switch provider consistently), else
    the ``invalid_response`` site code."""
    err = getattr(response, "error", None) if response is not None else None
    code = getattr(err, "code", None) if err is not None else None
    if code is None and isinstance(err, dict):
        code = err.get("code")
    try:
        return _INVALID_RESPONSE_CODES.get(int(code), "invalid_response") if code is not None else "invalid_response"
    except (TypeError, ValueError):
        return "invalid_response"


def exit_reason_failure(turn_exit_reason: Any) -> Optional[ExitFailure]:
    """:class:`ExitFailure` for a loop exit that carries a failure verdict, else None."""
    reason = str(turn_exit_reason or "")
    for prefix, code, retryable, fails_turn in _EXIT_REASON_FAILURES:
        if reason.startswith(prefix):
            return ExitFailure(code, retryable, fails_turn)
    return None


def is_max_iteration_handoff(result: Any) -> bool:
    """A non-failed, non-interrupted ``max_iterations_reached(N/N)`` result that still carries a
    summary. ``completed`` is False because the work did not finish in that turn, but the turn
    itself is a resumable boundary — not a failure — so cron delivers the summary and an active
    ``/goal`` may judge it (#102213). Provider/API failures never match (cf. #63180)."""
    if not isinstance(result, dict):
        return False
    if result.get("failed") is True or result.get("interrupted") is True:
        return False
    if result.get("completed") is not False:
        return False
    reason = result.get("turn_exit_reason")
    if not (isinstance(reason, str) and reason.startswith("max_iterations_reached(")):
        return False
    return bool(str(result.get("final_response") or "").strip())


TurnOutcome = Literal["interrupted", "budget_handoff", "unfinished", "complete"]


# The key ``run_conversation`` stamps the verdict under, once, at the turn boundary
# (``agent/conversation_loop.py``). It is a record for wire readers (SDK, plugins, JSON emitters);
# in-process surfaces call ``classify_turn_outcome`` on the dict they hold, so a later
# owner-applied flag (a gateway stop, settlement's ``failed`` stamp) is never shadowed by it.
TURN_OUTCOME_KEY = "turn_outcome"


def classify_turn_outcome(result: Any) -> TurnOutcome:
    """How a ``run_conversation`` result ended: the one turn-outcome owner. Every surface (gateway
    settlement and receipts, API run/response/chat status, CLI exit codes and notify, goal judging)
    projects this value through its own table instead of reading the flags itself.

    ``unfinished`` covers failed turns and cut-off ones, which carry ``partial``/``error`` but no
    ``failed`` key (``partial_result``); no result at all is unfinished.

    Rule for an explicit ``failed=False`` next to ``error`` (a compression deferral, a soft partial):
    the turn is ``unfinished``. ``failed`` answers "did the turn fault?" (retry/telemetry), which a
    deferral may deny; the outcome answers "did the turn finish?", and a turn that carries an
    ``error``, a ``partial`` or ``completed=False`` did not."""
    if not isinstance(result, dict):
        return "unfinished"
    if result.get("interrupted"):
        return "interrupted"
    if is_max_iteration_handoff(result):
        return "budget_handoff"
    if result.get("failed") or result.get("error") or result.get("partial") or result.get("completed") is False:
        return "unfinished"
    return "complete"


def stamp_turn_outcome(result: Any) -> None:
    """Record ``classify_turn_outcome`` on *result* under :data:`TURN_OUTCOME_KEY` (a no-op for a
    non-dict). Called at the turn boundary, and again by any owner that rewrites the flags."""
    if isinstance(result, dict):
        result[TURN_OUTCOME_KEY] = classify_turn_outcome(result)


def kept_answer_text(result: Any) -> bool:
    """Whether an unfinished turn's ``final_response`` is model answer text worth showing as done.
    A producer that states ``answer_kept`` decides; otherwise text equal to ``error`` is Hermes's own
    copy, and a ``failed`` result's text is copy unless it is also ``partial``."""
    if not isinstance(result, dict):
        return False
    text = result.get("final_response")
    if not (isinstance(text, str) and text.strip()):
        return False
    if "answer_kept" in result:
        return bool(result["answer_kept"])
    error = str(result.get("error") or "")
    return bool((result.get("partial") or not result.get("failed")) and text.strip() != error.strip())


# Hermes's own lines inside a streamed reply: the text around them is the model's.
STREAM_RECONNECTING_NOTICE = "⚠ Connection dropped mid tool-call; reconnecting…"
CODEX_RECONNECTING_NOTICE = "⚠ Connection dropped; reconnecting…"
_STALLED_TOOL_NOTICE = ("⚠ Stream stalled mid tool-call ({names}); the action was not executed. "
                        "Ask me to retry if you want to continue.")
_STREAM_NOTICES_RE = re.compile(r"\s*(?:{}|{}|{})\s*".format(
    re.escape(STREAM_RECONNECTING_NOTICE), re.escape(CODEX_RECONNECTING_NOTICE),
    r"[^\n]*?".join(map(re.escape, _STALLED_TOOL_NOTICE.split("{names}")))))


def stalled_tool_notice(names: list[str]) -> str:
    """The line a reply gets when its stream died inside a tool call."""
    more = f", +{len(names) - 3} more" if len(names) > 3 else ""
    return _STALLED_TOOL_NOTICE.format(names=", ".join(names[:3]) + more)


def without_stream_notices(text: str) -> str:
    """*text* without the lines above, for a place where only the model's words may appear."""
    return _STREAM_NOTICES_RE.sub("\n\n", text).strip() if _STREAM_NOTICES_RE.search(text) else text


def safe_failed_reply(result: dict[str, Any], text: Any) -> Any:
    """*text*, the reply of an unfinished turn, as a client may show it. A failed turn answers with the provider's
    own error text, which can quote a credential, so it is masked. A ``partial`` reply holds what the model wrote,
    kept as written, and may hold the error after it (the Codex runtime, a provider that failed mid-answer):
    there only the part from the error on is masked."""
    from agent.redact import redact_for_egress

    error = str(result.get("error") or "").strip()
    if not (error or result.get("failed")):
        return text
    text, start = str(text or ""), 0
    if result.get("partial"):
        start = text.find(error) if error else -1
        if start < 0:
            return text
    return text[:start] + redact_for_egress(text[start:], urls=True, keep_phone_numbers=True)


def is_goal_evidence_turn(result: Any) -> bool:
    """Whether the turn's reply is an answer the ``/goal`` and ``/loop --until`` judges may grade."""
    return classify_turn_outcome(result) in ("complete", "budget_handoff")


# ---- chat copy tables -----------------------------------------------------------------------

_NEXT_STEPS_RETRY = "Wait a minute and send /retry, or switch models with /model."
_NEXT_STEPS_LOOP = (
    "Your message is saved. Send `continue` to try again, or start a new session with /new. "
    "If it happens again, run `hermes doctor` and share the error details."
)

# Lead sentence per classifier reason once retries and fallback are exhausted.
_EXHAUSTED_LEADS: dict[str, str] = {
    FailoverReason.rate_limit.value: "{label} rate-limited every one of {attempts} attempts",
    FailoverReason.upstream_rate_limit.value: "{label} rate-limited every one of {attempts} attempts",
    FailoverReason.overloaded.value: "{label} reported it was overloaded on all {attempts} attempts",
    FailoverReason.server_error.value: "{label} returned a server error on all {attempts} attempts",
    FailoverReason.timeout.value: "{label} didn't respond in time on any of {attempts} attempts",
}
_EXHAUSTED_DEFAULT_LEAD = "{label} didn't answer after {attempts} attempts"
# One attempt: an attended free-tier session ended the cycle on a cooldown longer than it waits.
_EXHAUSTED_FIRST_ATTEMPT_LEADS: dict[str, str] = {
    FailoverReason.rate_limit.value: "{label} is rate-limiting requests right now",
    FailoverReason.upstream_rate_limit.value: "{label} is rate-limiting requests right now",
}

# Terminal copy for a non-retryable provider rejection, keyed by classifier reason.
_NONRETRYABLE_COPY: dict[str, str] = {
    FailoverReason.reasoning_configuration.value: (
        "{label} rejected the configured reasoning level for {model}. Choose an available reasoning effort "
        "in the session/model settings or the relevant auxiliary task's reasoning_effort setting."
    ),
    FailoverReason.model_not_found.value: (
        "Model '{model}' isn't available on {label}. Pick a different model with /model "
        "(or `hermes model` in a terminal).{prefix_hint}"
    ),
    FailoverReason.format_error.value: (
        "{label} rejected this request as malformed, so the model didn't answer. Start a clean "
        "session with /new or switch models with /model; if it keeps happening, run `hermes doctor`."
    ),
    FailoverReason.role_alternation.value: (
        "{label} requires user and assistant turns to strictly alternate and rejected this "
        "conversation's shape. Start a clean session with /new or switch models with /model."
    ),
    FailoverReason.ssl_cert_verification.value: (
        "Hermes couldn't verify {label}'s security certificate, so the connection was refused. "
        "This is usually a corporate proxy or an outdated certificate store on this computer — "
        "see the terminal or `{home}/logs/agent.log` for the exact fix, or try another provider "
        "with /model."
    ),
    FailoverReason.provider_policy_blocked.value: (
        "{label} refused this request because of a policy on your account (its data/privacy "
        "settings, or a block the model's upstream provider placed on the account), so the model "
        "didn't answer and retrying won't help. Check the account with the provider, or switch "
        "models with /model."
    ),
    FailoverReason.data_policy_denied.value: (
        "This chat holds a result from a connected app, and Hermes only sends that to models that "
        "do not train on your data. '{model}' on {label} may train on it, so nothing was sent. Switch "
        "to a no-training model with /model, or start a new chat with /new; retrying here is refused "
        "the same way."
    ),
    FailoverReason.upstream_blocked.value: (
        "A firewall/CDN in front of {label} blocked the request before it reached the model, so "
        "your key is probably fine. Set a custom User-Agent via the provider's extra_headers, check "
        "the proxy/WAF rules, or switch providers with /model."
    ),
    FailoverReason.region_blocked.value: (
        "{label} doesn't serve requests from the region this one came from, so '{model}' can't "
        "be reached from here; your key is fine. Switch to a provider that serves your region "
        "with /model (or route through one that does)."
    ),
    FailoverReason.guardrail_blocked.value: (
        "{label}'s prompt-injection guardrail rejected this request before it reached any model, so "
        "the key is fine — a scanner judged the request payload (tool output is scanned too, not "
        "just what you type), and retrying won't help. On OpenRouter: Workspaces → Guardrails → set "
        "Prompt injection detection to Redact or Flag, or allowlist the phrase under Settings → "
        "Privacy; the matched pattern names are in the error details."
    ),
}
DATA_POLICY_FREE_MODEL_COPY = (
    "This chat holds a result from a connected app, and Hermes only sends that to models that do not "
    "train on your data. Free models like '{model}' may train on what they receive, so no free model "
    "can take this chat. Upgrade with /billing upgrade to use a no-training model, or start a new chat "
    "with /new."
)


def is_free_model(model: Any) -> bool:
    return str(model or "").strip().endswith(":free")


_NONRETRYABLE_DEFAULT_COPY = (
    "{label} rejected the request and retrying won't help. Pick another model with /model, "
    "or check the details in `{home}/logs/agent.log`."
)
_AUTH_COPY: dict[str, str] = {
    "oauth": "{label} rejected your sign-in, so the model can't be reached. Sign in again: `{relogin}`.",
    "api_key": (
        "{label} rejected your API key, so the model can't be reached. Update it in "
        "Settings → Providers, or run `hermes setup` in a terminal."
    ),
}

# ``--base-url`` alone on another host than the profile's provider: no saved key was sent. Never names the URL,
# which can hold a token.
TYPED_ENDPOINT_KEY_COPY = (
    "The endpoint you gave with --base-url asks for a key, and none was sent: Hermes does not send a saved "
    "key to a new address. Start again with --api-key <key>, or with --provider <name> to use that "
    "provider's saved key (an xAI sign-in works only at xAI's own address)."
)


def typed_endpoint_needs_key(agent: Any) -> bool:
    """Whether *agent* sent no key to an endpoint typed at launch without a provider."""
    from gateway.session_policy import on_typed_endpoint, typed_launch_url
    from hermes_cli.runtime_provider_missing_key import NO_KEY_PLACEHOLDER

    return bool(typed_launch_url()) and agent.api_key == NO_KEY_PLACEHOLDER and on_typed_endpoint(agent.base_url)


CONTENT_POLICY_NEXT_STEPS = (
    "That message has been left out of this conversation, so you're not stuck — just ask "
    "something else and you can keep going. Rewording it, removing any sensitive attachments, "
    "or switching models with /model can also help. If a later message is refused too, start a "
    "new chat with /new (in a Bot Chat, Archive it from its tab menu)."
)

# ---- one reason → "what happened" gloss, shared by cron, subagent and chat notices ------------

# FailoverReason / site code → one clause (no HTTP codes, no "provider" jargon). ``{subject}``
# is who was asking ("the job", "it"), ``{possessive}`` its possessive ("the job's", "its").
# Reasons absent here are NOT provider-shaped; callers fall back to the raw error text.
FAILURE_CAUSE_GLOSS: dict[str, str] = {
    FailoverReason.timeout.value: "the AI model service did not respond in time",
    FailoverReason.rate_limit.value: "the AI model service was rate-limited (too many requests)",
    FailoverReason.upstream_rate_limit.value: "the AI model service was rate-limited (too many requests)",
    FailoverReason.overloaded.value: "the AI model service is overloaded right now",
    FailoverReason.server_error.value: "the AI model service returned an internal error",
    FailoverReason.billing.value: "the AI model service says the account's usage or credit limit is reached",
    # Wire-level billing code (not a FailoverReason) that error_surface routes to the billing layer.
    "billing_unverified": "the AI model service says the account's usage or credit limit is reached",
    FailoverReason.auth.value: "the AI model service rejected the sign-in",
    FailoverReason.auth_permanent.value: "the AI model service rejected the sign-in",
    FailoverReason.upstream_blocked.value: "a firewall/CDN in front of the AI model service blocked the request",
    FailoverReason.region_blocked.value: "the AI model service does not serve requests from this region",
    FailoverReason.reasoning_configuration.value: (
        "the AI model service does not allow the configured reasoning level for this model"
    ),
    FailoverReason.guardrail_blocked.value: "the AI model service's prompt-injection guardrail rejected the request",
    FailoverReason.model_not_found.value: "the model {subject} uses was not found at the AI model service",
    FailoverReason.content_policy_blocked.value: "the AI model service's safety filter rejected the request",
    FailoverReason.provider_policy_blocked.value: (
        "the AI model service refused the request because of a policy on the account"
    ),
    FailoverReason.data_policy_denied.value: (
        "{possessive} context holds a connected-app result that needs a model that does not train on data"
    ),
    "context_overflow": "{possessive} request grew too large for the model",
    "payload_too_large": "{possessive} request grew too large for the model",
}


def failure_cause_gloss(reason: Any, *, subject: str = "it", possessive: str = "its") -> Optional[str]:
    """Plain clause for a classified ``failure_reason``; None when the reason has no gloss."""
    template = FAILURE_CAUSE_GLOSS.get(str(reason or ""))
    return template.format(subject=subject, possessive=possessive) if template else None


# ---- site-code copy -------------------------------------------------------------------------

# Chat copy for the codes in SITE_FAILURE_CODES that a loop site renders itself
# (``empty_response`` is worded by agent/turn_explainers.py, ``session_busy`` by the lease).
_FAILURE_CODE_COPY: dict[str, str] = {
    "context_overflow": (
        "This conversation has grown too long for {model} to read, and Hermes couldn't shrink "
        "it enough automatically. Start a new session with /new (your history is kept), or try "
        "/compress once more. Switching to a model with a bigger context window also works."
    ),
    "malformed_tool_call": (
        "{model} kept sending tool calls whose arguments were not valid JSON objects, so those "
        "malformed calls did not run, even after being shown the error. Earlier actions in this "
        "turn may have completed. Switch to a different model with /model, or ask for the work in "
        "smaller steps."
    ),
    "truncated": (
        "The model's reply was cut off before it finished (it hit its output length limit), so "
        "Hermes didn't run the incomplete action. Nothing was changed. Send `continue`, ask for "
        "the work in smaller steps, or lower reasoning effort with `/reasoning low`."
    ),
    "invalid_response": (
        "{label} sent back an empty or broken reply {attempts} times — it is probably overloaded "
        "or rate-limiting you. " + _NEXT_STEPS_RETRY + "\n\nDetails: {detail}"
    ),
    "loop_error": (
        "Hermes hit repeated errors and stopped this turn so it wouldn't keep retrying. "
        + _NEXT_STEPS_LOOP + "\n\nDetails: {detail}"
    ),
    "interpreter_shutdown": (
        "Hermes was shutting down and stopped this turn. Your conversation is saved — reopen "
        "it{resume} and send your message again."
    ),
}

# One-off outcome strings: deterministic loop exits that are NOT failure codes (the result
# they ride carries a code from the table above, or none at all).
_ONE_OFF_COPY: dict[str, str] = {
    "payload_too_large": (
        "This conversation (including attachments) has grown too large to send to {model}, and "
        "Hermes couldn't shrink it enough automatically. Start a new session with /new (your "
        "history is kept), or try /compress once more."
    ),
    "compression_disabled": (
        "This conversation is too long for {model} and automatic shrinking is turned off in "
        "your settings (compression.enabled). Run /compress to shrink it now, /new to start "
        "fresh, or pick a model with a bigger context window."
    ),
    # Transient: stamped ``server_error`` (agent/turn_overflow.py), so the gateway keeps the user's
    # message in the transcript and does not auto-reset the session.
    "server_context_rejection": (
        "The model server rejected this request as too large, but this conversation is only "
        "about {tokens:,} tokens — well under the {window:,}-token window Hermes knows for "
        "{model} — so shrinking it would not help. Another request on the same server (for "
        "example a background memory review from an earlier session) was probably holding its "
        "capacity, or the server runs {model} with a smaller window than Hermes assumes. Wait a "
        "moment and send /retry; if it keeps happening, check the server's context setting."
    ),
    # Rides failure_reason="truncated": args were cut mid-JSON but the model never reported
    # an output-length stop, so don't claim it hit one (#91717).
    "truncated_unreported": (
        "The model's action arrived cut off partway through, so Hermes didn't run it. Nothing was changed. The model didn't report hitting its output "
        "limit, so this was most likely a dropped connection or a provider/router cutting the "
        "reply short. Send /retry; if it keeps happening, ask for the work in smaller steps."
    ),
    "stream_dropped_tool_call": (
        "The connection to {label} kept dropping while the model was writing a large action, "
        "so nothing was run. Check your network and send /retry; asking for the file in smaller "
        "pieces also helps."
    ),
    # Rides failure_reason="truncated": clean EOF (no transport error, no finish_reason)
    # mid tool-call, retries exhausted — not a network problem on the user's side (#102766).
    "stream_closed_tool_call": (
        "{label} kept closing the stream before the model finished writing its action, without "
        "reporting an error, so nothing was run. This is usually the provider or a proxy in front "
        "of it cutting long replies short. Send /retry; asking for the work in smaller steps also helps."
    ),
    # Rides failure_reason="loop_error" (advisory; the turn is incomplete, not failed).
    "local_processing_error": (
        "Hermes hit an internal error while handling the model's reply and stopped this turn. "
        + _NEXT_STEPS_LOOP + "\n\nDetails: {detail}"
    ),
    "max_iterations_no_summary": (
        "I ran out of steps for this turn ({limit} tool calls) before finishing, and couldn't "
        "produce a summary. Send `continue` to keep going, or raise `max_iterations` in your config."
    ),
    "nous_rate_limit": (
        "Wait for the reset and send /retry, or switch models with /model. To avoid waits, add "
        "a backup provider with `hermes fallback add`."
    ),
}
_SITE_COPY: dict[str, str] = {**_FAILURE_CODE_COPY, **_ONE_OFF_COPY}


def site_copy(code: str, **fields: Any) -> str:
    """Chat copy for a failure code or one-off loop outcome; unknown fields default to empty strings."""
    fields.setdefault("home", display_hermes_home())
    return _SITE_COPY[code].format_map(_Defaults(fields))


def exhausted_copy(reason: str, *, label: str, attempts: int, summary: str, reset_seconds: Optional[float] = None,
                   error: Any = None) -> str:
    """Chat copy once retries + fallback are exhausted (``max_retries_exhausted_result``). A rate
    limit whose reset window is known names it: an 8.6h plan quota is not "wait a minute" (#89401).
    A stream cut by ``agent.stream_max_lifetime`` names the setting: the provider was responding,
    so neither waiting nor a backup provider helps."""
    if isinstance(error, StreamLifetimeExceeded):
        return (f"The response was still streaming when agent.stream_max_lifetime ({error.cap:g}s) cut it, "
                f"on all {attempts} attempts. Raise agent.stream_max_lifetime, or set it to 0 to turn the "
                "cap off, if this model legitimately streams this long.")
    first_attempt = attempts == 1 and reason in _EXHAUSTED_FIRST_ATTEMPT_LEADS
    lead = (_EXHAUSTED_FIRST_ATTEMPT_LEADS if first_attempt else _EXHAUSTED_LEADS).get(
        reason, _EXHAUSTED_DEFAULT_LEAD).format(label=label, attempts=attempts)
    # The free-tier cutoff (one attempt) fires on any cooldown over a minute, so it always names the reset.
    if reset_seconds is not None and (reset_seconds >= 120 or first_attempt and reset_seconds > 0):
        from agent.retry_utils import format_reset_window
        situation = (f"its usage limit resets in {format_reset_window(reset_seconds)}. "
                     "Send /retry after that, or switch models with /model.")
    else:
        situation = f"it looks temporarily unavailable. {_NEXT_STEPS_RETRY}"
    return (
        f"{lead} — {situation} To avoid this in future, "
        f"add a backup provider with `hermes fallback add`.\n\nProvider said: {summary}"
    )


def limit_reset_copy(resets_at: float, now: Optional[float] = None) -> str:
    """One chat/CLI line naming when the provider says the limit lifts (#98852): the Retry-After
    / ``resets_at`` the loop already honours for backoff, shown to the user instead of a bare
    "wait a minute". Local wall-clock time plus the remaining wait; empty once it has passed."""
    now = time.time() if now is None else now
    remaining = int(resets_at - now)
    if remaining <= 0:
        return ""
    hours, minutes = divmod((remaining + 59) // 60, 60)
    wait = f"{hours}h {minutes:02d}m" if hours else f"{minutes}m"
    return f"Limit resets at {time.strftime('%H:%M', time.localtime(resets_at))} (in {wait})."


def oauth_relogin_command(provider: Any) -> str:
    """The exact re-login command for a rejected OAuth grant, naming the provider slug and the active
    named profile: a profile's credentials are its own (93889b770da), so a bare ``hermes auth`` from
    the root profile re-signs the wrong store and the goal judge, reading a bare 401, guesses which
    service revoked the token (#114012)."""
    from hermes_constants import profile_cli_selector

    slug = str(provider or "").strip().lower()
    if slug == "nous":
        return f"hermes {profile_cli_selector()}portal"
    if slug == QWEN_OAUTH_PROVIDER:
        # `auth add` only re-reads the discontinued login's token file; `hermes model` picks a replacement.
        return f"hermes {profile_cli_selector()}model"
    return external_cli_relogin_command(slug) or f"hermes {profile_cli_selector()}auth add {slug} --type oauth"


# Qwen OAuth was discontinued upstream (2026-04-15): no sign-in renews its token, so every
# surface names one remedy, an API-key Qwen provider picked in `hermes model` (#161244).
QWEN_OAUTH_PROVIDER = "qwen-oauth"
_QWEN_API_KEY_PROVIDERS = ("alibaba-token-plan", "alibaba-coding-plan", "alibaba")
_DISCONTINUED_LOGIN_COPY = "{label} rejected your saved sign-in, so the model can't be reached. {remedy}"


def discontinued_login_remedy(provider: Any, *, command: str = "") -> str:
    """The switch-provider sentence for a provider whose sign-in can no longer be renewed, else "".
    ``command`` names the setting the failing run actually reads when it is not ``model.provider``
    (``hermes model`` writes only that), e.g. ``cron.model_provider`` for an unpinned cron job."""
    if str(provider or "").strip().lower() != QWEN_OAUTH_PROVIDER:
        return ""
    # A config key takes the slug, not the label: name both when the remedy is a `config set`.
    *rest, last = (provider_label_for(slug) + (f" (`{slug}`)" if command else "") for slug in _QWEN_API_KEY_PROVIDERS)
    return (
        "Qwen OAuth sign-in was discontinued, so Hermes can't sign you in again: switch to an "
        f"API-key Qwen provider with `{command or oauth_relogin_command(provider)}`: {', '.join(rest)} or {last}."
    )


def declared_login_command(profile: Any) -> str:
    """The shell command for a plugin CLI's own sign-in: its resolved binary plus ``login_args``, or "".

    Built from the profile's declaration and a PATH lookup only: hints are rendered on the gateway's
    event loop, and a plugin's ``setup_status()`` can run its CLI (``claude auth status``) for seconds."""
    login_args = tuple(getattr(profile, "login_args", ()) or ())
    if profile is None or not login_args:
        return ""
    from hermes_cli.auth_external_process import external_process_command_and_path

    command, resolved = external_process_command_and_path(profile)
    binary = resolved or command
    login_env = profile.login_env() if callable(getattr(profile, "login_env", None)) else {}
    return render_login_command([binary, *(str(part) for part in login_args)], env=login_env) if binary else ""


def render_login_command(argv: list[str], env: Optional[dict] = None) -> str:
    """``argv`` (after ``env`` assignments) as one line a user can paste into this host's shell, or "" when
    no single line would run (see ``login_command_line``)."""
    import sys

    return login_command_line(argv, env, windows=sys.platform == "win32")


def login_command_line(argv: list[str], env: Optional[dict] = None, *, windows: bool) -> str:
    """``render_login_command`` with the platform as data.

    POSIX: ``NAME=value cmd args`` (shell-quoted). Windows: no POSIX quotes, and a quoted path runs in
    cmd.exe but not PowerShell (it needs ``&``), so a spaced path with no env is "" (the caller's fallback,
    valid in both shells). Env assignments exist in only one form per shell; Windows gets PowerShell's,
    the default terminal shell there, because dropping them signs the CLI's default login in instead."""
    if not windows:
        import shlex

        prefix = "".join(f"{name}={shlex.quote(str(value))} " for name, value in (env or {}).items())
        return prefix + shlex.join(argv)
    if env:
        return powershell_command_line(argv, env)
    import subprocess

    line = subprocess.list2cmdline(argv)
    return "" if line.startswith('"') else line


def powershell_command_line(argv: list[str], env: Optional[dict] = None) -> str:
    """``argv`` as one PowerShell line: ``$env:NAME='value'; & '<exe>' args`` (``&`` runs a quoted path).

    Single-quoted literals, because PowerShell expands ``$`` and backticks inside double quotes, so a
    ``C:\\Users\\Jane $Dev`` path would otherwise run a different path."""
    def _literal(value: object) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    def _arg(value: object) -> str:
        text = str(value)
        return text if re.fullmatch(r"[\w\-./:\\=@]+", text) else _literal(text)

    assignments = "".join(f"$env:{name}={_literal(value)}; " for name, value in (env or {}).items())
    return f"{assignments}& {' '.join([_literal(argv[0]), *map(_arg, argv[1:])])}"


def external_cli_relogin_command(slug: str) -> str:
    """The re-login for an ``external_process`` plugin whose vendor CLI owns the sign-in, else "".

    A declared CLI login wins even when the plugin also ships an ``auth_handler``: the handler's
    ``hermes auth add`` fills a credential pool, which does not renew the CLI's own expired login.
    With no declaration, a handler-less plugin gets ``hermes model`` (``auth add`` refuses it, and
    the picker runs the CLI login, though it also saves the provider as the default) while a
    handler-shipping one keeps its ``hermes auth add`` command ("" here)."""
    from hermes_cli.auth_plugin_providers import plugin_auth_handler, plugin_profile
    from hermes_constants import profile_cli_selector

    profile = plugin_profile(slug)
    if getattr(profile, "auth_type", "") != "external_process":
        return ""
    declared = declared_login_command(profile)
    if declared or plugin_auth_handler(slug) is not None:
        return declared
    return f"hermes {profile_cli_selector()}model"


def auth_add_command(slug: str, *, auth_type: Optional[str] = None) -> str:
    """``hermes [-p <profile> ]auth add <slug>[ --type <auth_type>]`` for the active profile's store."""
    from hermes_constants import profile_cli_selector

    return f"hermes {profile_cli_selector()}auth add {slug}" + (f" --type {auth_type}" if auth_type else "")


def relogin_command_hint(provider: Any, agent: Any = None) -> str:
    """Re-sign-in command for a rejected credential on surfaces that may not know the provider:
    the exact OAuth command for a known OAuth slug (or when ``agent``'s live credential is a sign-in),
    ``hermes auth add <slug>`` for a known API-key slug, and the ``<provider>`` placeholder when the
    slug is unknown — always carrying the ``-p <profile>`` selector so a profile user never re-signs
    the ROOT store (#114012)."""
    slug = str(provider or "").strip().lower()
    if not slug:
        return auth_add_command("<provider>")
    from agent.error_surface import auth_kind

    if external_cli_relogin_command(slug) or auth_kind(slug, agent) == "oauth":
        return oauth_relogin_command(slug)
    return auth_add_command(slug)


def nonretryable_copy(
    classified: Any, *, provider: Any, model: Any, summary: str, prefix_suggestion: Optional[str] = None,
    agent: Any = None,
) -> str:
    """Chat copy for a terminal non-retryable rejection (auth, model missing, TLS, generic 4xx).

    ``agent`` is the turn's agent: a sign-in it sent (a Claude Code login on Anthropic) gets the
    re-login copy even when the provider sits on the API-keys tab (#158828)."""
    label = provider_label_for(provider)
    display = (getattr(classified, "error_context", None) or {}).get("display_message")
    if isinstance(display, str) and display.strip():
        # The provider worded the refusal and its next step itself (a CLI plugin naming the exact install or
        # sign-in command for THIS profile's login): shown as is, so every surface says what the provider says.
        return display.strip()
    if getattr(classified, "is_auth", False):
        from agent.error_surface import auth_kind

        if typed_endpoint_needs_key(agent):
            return f"{TYPED_ENDPOINT_KEY_COPY}\n\nProvider said: {summary}"
        template = _AUTH_COPY[auth_kind(str(provider or ""), agent)]
    else:
        template = _NONRETRYABLE_COPY.get(classified.reason.value, _NONRETRYABLE_DEFAULT_COPY)
        if classified.reason is FailoverReason.data_policy_denied and is_free_model(model):
            template = DATA_POLICY_FREE_MODEL_COPY
    prefix_hint = (
        f" If you typed the name yourself it may be missing its vendor prefix — did you mean "
        f"'{prefix_suggestion}'?"
        if prefix_suggestion else ""
    )
    remedy = discontinued_login_remedy(provider) if getattr(classified, "is_auth", False) else ""
    if remedy:
        template = _DISCONTINUED_LOGIN_COPY
    relogin = oauth_relogin_command(provider) if "{relogin}" in template else ""
    body = template.format(label=label, model=model, home=display_hermes_home(), prefix_hint=prefix_hint,
                           relogin=relogin, remedy=remedy)
    return f"{body}\n\nProvider said: {summary}"


def content_policy_copy(*, label: str, summary: str) -> str:
    return (
        f"{label}'s safety filter refused this request, so the model didn't answer. "
        f"{CONTENT_POLICY_NEXT_STEPS}\n\nProvider said: {summary}"
    )


def short_detail(exc: Any, limit: int = 200) -> str:
    """First line of an exception's text, capped, for a trailing ``Details:`` line."""
    text = (str(exc) or type(exc).__name__).strip().splitlines()
    first = text[0] if text else type(exc).__name__
    return first if len(first) <= limit else first[: limit - 1] + "…"


class _Defaults(dict):
    def __missing__(self, key: str) -> str:
        return ""


# Terminal status label per non-retryable reason (default names the HTTP status).
_NONRETRYABLE_LABELS = {
    FailoverReason.reasoning_configuration: "Reasoning configuration rejected; configure an available reasoning effort",
    FailoverReason.content_policy_blocked: "The provider's safety filter refused this request",
    FailoverReason.upstream_blocked: "A firewall/CDN in front of the provider blocked this request",
    FailoverReason.region_blocked: "The provider does not serve requests from your region",
    FailoverReason.guardrail_blocked: "The provider's prompt-injection guardrail rejected this request",
    FailoverReason.ssl_cert_verification: "The provider's security certificate could not be verified",
    # Only reached after the one-shot image shrink ran (recover_after_classification sets the flag first).
    FailoverReason.image_too_large: "Request still exceeded the provider's size limit after shrinking images",
}
_REASON_EXTRA_LINES = {FailoverReason.region_blocked: (  # Extra guidance without branching the ladder below.
    "   💡 The provider doesn't serve this region for this model — the key itself was accepted.",
    "      Switch providers (or egress from a supported region) with /model.")}
