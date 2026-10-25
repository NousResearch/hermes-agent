"""User-facing copy and ``failure_reason`` stamping for terminal failed-turn results.

Every terminal result dict the turn loop returns must carry ``failure_reason`` (a
``FailoverReason`` value or one of :data:`SITE_FAILURE_CODES`) and ``failure_retryable`` so
``agent/error_surface.py`` yields a specific descriptor instead of ``unknown``. The copy
tables here say WHAT happened and WHAT TO DO in plain words; raw provider detail rides a
trailing "Provider said:" / "Details:" line.

The copy lives in the catalog (``explainer.failure.*`` / ``explainer.cause.*``). Every builder
returns English by default: that is the text a result's ``error`` stores, transcripts persist and
the gateway matches. Pass ``lang=None`` for the active language when the text is only shown to a
person (a ``final_response`` that is never written back as an assistant row).
"""

from __future__ import annotations

import time
from string import Formatter
from typing import Any, Dict, NamedTuple, Optional, Tuple

from agent.error_classifier import FailoverReason
from agent.stream_max_lifetime import StreamLifetimeExceeded
from agent.i18n import DEFAULT_LANGUAGE, t, tl
from hermes_constants import display_hermes_home
from persistence.conversation.messages import (
    CONTENT_REFUSED_DISPLAY_KIND, CONTENT_REFUSED_METADATA_KEY, CONTENT_REFUSED_NOTICE,
)

# Failure codes minted by loop sites that are not provider verdicts (see module docstring).
SITE_FAILURE_CODES = frozenset({
    "context_overflow", "truncated", "invalid_response", "empty_response", "loop_error",
    "interpreter_shutdown", "session_busy", "gateway_connection", "host_error",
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
PARTIAL_FAILED_TURN_NOTICE = (
    "This turn did not complete. Some actions may already have run; verify their effects "
    "before resending."
)
# A turn no person sent (a cron run, a process completion, a webhook delivery) lost across a gateway
# restart, or fenced inside the running owner (a lost managed worker): it settles interrupted and is
# never re-run, so nobody is asked to resend it (#134889 GW-10). Neutral: not every path restarted.
AUTOMATION_INTERRUPTED_NOTICE = (
    "An automated delivery was interrupted and was not run again. Some "
    "actions may already have run; verify their effects."
)
# Durable tail roles a failed turn leaves open: its accepted ``user`` row, or the ``tool`` row of a
# call that ran before the failure. An ``assistant`` tail is already closed (a reply or a boundary).
OPEN_TURN_TAIL_ROLES = frozenset({"user", "tool"})
# ``messages.display_kind`` of that row: display-only (stripped before every provider request),
# so renderers show a Hermes notice and room pollers never read it as the model's reply.
FAILED_TURN_DISPLAY_KIND = "failed_turn"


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
        FAILED_TURN_NOTICE, PARTIAL_FAILED_TURN_NOTICE, AUTOMATION_INTERRUPTED_NOTICE,
    ):
        return FAILED_TURN_DISPLAY_KIND
    return None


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


def _copy(key: str, *, lang: Optional[str] = DEFAULT_LANGUAGE, **fields: Any) -> str:
    """Canonical source for storage; layered translations only for an explicit presentation request."""
    return str(tl(key, **fields)) if lang == DEFAULT_LANGUAGE else t(key, lang=lang, **fields)


# ---- chat copy tables -----------------------------------------------------------------------
# Values are catalog keys; the English source of every sentence is ``locales/en.yaml``.

# Lead clause per classifier reason once retries and fallback are exhausted.
_EXHAUSTED_LEADS: dict[str, str] = {
    FailoverReason.rate_limit.value: "explainer.failure.exhausted_lead.rate_limit",
    FailoverReason.upstream_rate_limit.value: "explainer.failure.exhausted_lead.rate_limit",
    FailoverReason.overloaded.value: "explainer.failure.exhausted_lead.overloaded",
    FailoverReason.server_error.value: "explainer.failure.exhausted_lead.server_error",
    FailoverReason.timeout.value: "explainer.failure.exhausted_lead.timeout",
}
_EXHAUSTED_DEFAULT_LEAD = "explainer.failure.exhausted_lead.default"
_EXHAUSTED_FIRST_ATTEMPT_LEADS: dict[str, str] = {
    FailoverReason.rate_limit.value: "explainer.failure.exhausted_lead.first_rate_limit",
    FailoverReason.upstream_rate_limit.value: "explainer.failure.exhausted_lead.first_rate_limit",
}

# Terminal copy for a non-retryable provider rejection, keyed by classifier reason.
_NONRETRYABLE_COPY: dict[str, str] = {
    reason.value: f"explainer.failure.nonretryable.{reason.value}"
    for reason in (
        FailoverReason.model_not_found, FailoverReason.format_error, FailoverReason.role_alternation,
        FailoverReason.ssl_cert_verification, FailoverReason.provider_policy_blocked,
        FailoverReason.upstream_blocked, FailoverReason.data_policy_denied,
        FailoverReason.region_blocked, FailoverReason.reasoning_configuration, FailoverReason.guardrail_blocked,
    )
}
_NONRETRYABLE_DEFAULT_COPY = "explainer.failure.nonretryable.default"
_AUTH_COPY: dict[str, str] = {"oauth": "explainer.failure.auth_oauth", "api_key": "explainer.failure.auth_api_key"}

DATA_POLICY_FREE_MODEL_COPY = "This chat holds a result from a connected app, and Hermes only sends that to models that do not train on your data. Free models like '{model}' may train on what they receive, so no free model can take this chat. Upgrade with /billing upgrade to use a no-training model, or start a new chat with /new."


def is_free_model(model: Any) -> bool:
    return str(model or "").strip().endswith(":free")


# English for importers that print it on their own line (CLI); chat copy is ``content_policy_copy``.
CONTENT_POLICY_NEXT_STEPS = (
    "That message has been left out of this conversation, so you're not stuck — just ask "
    "something else and you can keep going. Rewording it, removing any sensitive attachments, "
    "or switching models with /model can also help. If a later message is refused too, start a "
    "new chat with /new (in a Bot Chat, Archive it from its tab menu)."
)

# ---- one reason → "what happened" gloss, shared by cron, subagent and chat notices ------------

# FailoverReason / site code → catalog key of one clause (no HTTP codes, no "provider" jargon).
# Reasons absent here are NOT provider-shaped; callers fall back to the raw error text.
FAILURE_CAUSE_GLOSS: dict[str, str] = {
    FailoverReason.timeout.value: "explainer.cause.timeout",
    FailoverReason.rate_limit.value: "explainer.cause.rate_limit",
    FailoverReason.upstream_rate_limit.value: "explainer.cause.rate_limit",
    FailoverReason.overloaded.value: "explainer.cause.overloaded",
    FailoverReason.server_error.value: "explainer.cause.server_error",
    FailoverReason.billing.value: "explainer.cause.billing",
    # Wire-level billing code (not a FailoverReason) that error_surface routes to the billing layer.
    FailoverReason.region_blocked.value: "explainer.cause.region_blocked",
    FailoverReason.reasoning_configuration.value: "explainer.cause.reasoning_configuration",
    FailoverReason.guardrail_blocked.value: "explainer.cause.guardrail_blocked",
    "billing_unverified": "explainer.cause.billing",
    FailoverReason.auth.value: "explainer.cause.auth",
    FailoverReason.auth_permanent.value: "explainer.cause.auth",
    FailoverReason.upstream_blocked.value: "explainer.cause.upstream_blocked",
    FailoverReason.model_not_found.value: "explainer.cause.model_not_found",
    FailoverReason.content_policy_blocked.value: "explainer.cause.content_policy_blocked",
    FailoverReason.provider_policy_blocked.value: "explainer.cause.provider_policy_blocked",
    FailoverReason.data_policy_denied.value: "explainer.cause.data_policy_denied",
    "context_overflow": "explainer.cause.context_overflow",
    "payload_too_large": "explainer.cause.context_overflow",
}
# Clauses that name who was asking: a whole sentence per asker (``_job`` suffix for a cron job),
# so a translation never embeds an English "this job" / "the job's".
_ASKER_GLOSS_KEYS = frozenset({"explainer.cause.model_not_found", "explainer.cause.context_overflow", "explainer.cause.data_policy_denied"})
_JOB_ASKER = ("this job", "the job's")


def failure_cause_gloss(
    reason: Any, *, subject: str = "it", possessive: str = "its", lang: Optional[str] = None,
) -> Optional[str]:
    """Plain clause for a classified ``failure_reason`` in the active language (``lang`` to pin
    one); None when the reason has no gloss. ``subject``/``possessive`` name who was asking:
    ``("this job", "the job's")`` selects the cron phrasing, anything else the subagent one."""
    key = FAILURE_CAUSE_GLOSS.get(str(reason or ""))
    if key is None:
        return None
    if key in _ASKER_GLOSS_KEYS and (subject, possessive) == _JOB_ASKER:
        key += "_job"
    return _copy(key, lang=lang)


# ---- site-code copy -------------------------------------------------------------------------

# Chat copy for the codes in SITE_FAILURE_CODES that a loop site renders itself
# (``empty_response`` is worded by agent/turn_explainers.py, ``session_busy`` by the lease).
_FAILURE_CODE_COPY: dict[str, str] = {
    code: f"explainer.failure.{code}"
    for code in ("context_overflow", "truncated", "invalid_response", "loop_error", "interpreter_shutdown")
}

# One-off outcome strings: deterministic loop exits that are NOT failure codes (the result
# they ride carries a code from the table above, or none at all).
# ``server_context_rejection`` deliberately avoids the overflow phrases gateway/run_turn.py
# matches on (``_CONTEXT_OVERFLOW_ERROR_PHRASES``): this failure is transient, so the user's
# message must stay in the transcript and the session must not be auto-reset.
# ``truncated_unreported`` rides failure_reason="truncated": args were cut mid-JSON but the model
# never reported an output-length stop, so it doesn't claim one (#91717).
# ``stream_closed_tool_call`` rides failure_reason="truncated": clean EOF (no transport error, no
# finish_reason) mid tool-call, retries exhausted — not a network problem on the user's side (#102766).
# ``local_processing_error`` rides failure_reason="loop_error" (advisory; the turn is incomplete).
_ONE_OFF_COPY: dict[str, str] = {
    code: f"explainer.failure.{code}"
    for code in (
        "payload_too_large", "compression_disabled", "server_context_rejection", "truncated_unreported",
        "stream_dropped_tool_call", "stream_closed_tool_call", "local_processing_error",
        "max_iterations_no_summary", "nous_rate_limit",
    )
}
_SITE_COPY: dict[str, str] = {**_FAILURE_CODE_COPY, **_ONE_OFF_COPY}


def _blank_missing_fields(key: str, fields: dict[str, Any]) -> None:
    """Give every placeholder of the English template that ``fields`` lacks an empty string."""
    for _, name, _, _ in Formatter().parse(_copy(key, lang=DEFAULT_LANGUAGE)):
        if name:
            fields.setdefault(name, "")


def site_copy(code: str, *, lang: Optional[str] = DEFAULT_LANGUAGE, **fields: Any) -> str:
    """Chat copy for a failure code or one-off loop outcome; unknown fields default to empty strings.
    The English default carries its catalog key (``render_localized`` shows the active language)."""
    key = _SITE_COPY[code]
    fields.setdefault("home", display_hermes_home())
    _blank_missing_fields(key, fields)
    return tl(key, **fields) if lang == DEFAULT_LANGUAGE else t(key, lang=lang, **fields)


def exhausted_copy(
    reason: str, *, label: str, attempts: int, summary: str, reset_seconds: Optional[float] = None,
    error: Any = None, lang: Optional[str] = DEFAULT_LANGUAGE,
) -> str:
    """Chat copy once retries + fallback are exhausted (``max_retries_exhausted_result``). A rate
    limit whose reset window is known names it: an 8.6h plan quota is not "wait a minute" (#89401).
    A stream cut by ``agent.stream_max_lifetime`` names the setting: the provider was responding,
    so neither waiting nor a backup provider helps."""
    if isinstance(error, StreamLifetimeExceeded):
        return (f"The response was still streaming when agent.stream_max_lifetime ({error.cap:g}s) cut it, "
                f"on all {attempts} attempts. Raise agent.stream_max_lifetime, or set it to 0 to turn the "
                "cap off, if this model legitimately streams this long.")
    first_attempt = attempts == 1 and reason in _EXHAUSTED_FIRST_ATTEMPT_LEADS
    lead_key = (_EXHAUSTED_FIRST_ATTEMPT_LEADS if first_attempt else _EXHAUSTED_LEADS).get(
        reason, _EXHAUSTED_DEFAULT_LEAD)
    lead = _copy(lead_key, lang=lang, label=label, attempts=attempts)
    # A free-tier cutoff ends after one attempt, even for a reset shorter than two minutes.
    if reset_seconds is not None and (reset_seconds >= 120 or first_attempt and reset_seconds > 0):
        from agent.retry_utils import format_reset_window
        situation = _copy("explainer.failure.exhausted_situation_reset", lang=lang,
                      window=format_reset_window(reset_seconds))
    else:
        situation = _copy("explainer.failure.exhausted_situation_unavailable", lang=lang)
    return _copy("explainer.failure.exhausted", lang=lang, lead=lead, situation=situation, summary=summary)


def limit_reset_copy(resets_at: float, now: Optional[float] = None, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    """One chat/CLI line naming when the provider says the limit lifts (#98852): the Retry-After
    / ``resets_at`` the loop already honours for backoff, shown to the user instead of a bare
    "wait a minute". Local wall-clock time plus the remaining wait; empty once it has passed."""
    now = time.time() if now is None else now
    remaining = int(resets_at - now)
    if remaining <= 0:
        return ""
    hours, minutes = divmod((remaining + 59) // 60, 60)
    wait = (_copy("explainer.failure.limit_wait_hours", lang=lang, hours=hours, minutes=f"{minutes:02d}") if hours
            else _copy("explainer.failure.limit_wait_minutes", lang=lang, minutes=minutes))
    return _copy("explainer.failure.limit_resets", lang=lang,
             time=time.strftime('%H:%M', time.localtime(resets_at)), wait=wait)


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
    from hermes_cli.auth_external_process import external_process_command, resolve_external_process_command

    command = external_process_command(profile)
    binary = resolve_external_process_command(command) or command
    return render_login_command([binary, *(str(part) for part in login_args)]) if binary else ""


def render_login_command(argv: list[str]) -> str:
    """``argv`` as one line a user can paste into their shell, or "" when no single line would run."""
    import sys

    if sys.platform == "win32":
        # No POSIX quotes on Windows, and a quoted path runs in cmd.exe but not PowerShell (it needs `&`): keep the fallback.
        import subprocess

        line = subprocess.list2cmdline(argv)
        return "" if line.startswith('"') else line
    import shlex

    return shlex.join(argv)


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
    agent: Any = None, lang: Optional[str] = DEFAULT_LANGUAGE,
) -> str:
    """Chat copy for a terminal non-retryable rejection (auth, model missing, TLS, generic 4xx).

    ``agent`` is the turn's agent: a sign-in it sent (a Claude Code login on Anthropic) gets the
    re-login copy even when the provider sits on the API-keys tab (#158828)."""
    label = provider_label_for(provider)
    if getattr(classified, "is_auth", False):
        from agent.error_surface import auth_kind

        key = _AUTH_COPY[auth_kind(str(provider or ""), agent)]
    else:
        key = _NONRETRYABLE_COPY.get(classified.reason.value, _NONRETRYABLE_DEFAULT_COPY)
        if classified.reason is FailoverReason.data_policy_denied and is_free_model(model):
            key = "explainer.failure.nonretryable.data_policy_free_model"
    prefix_hint = (
        _copy("explainer.failure.model_prefix_hint", lang=lang, suggestion=prefix_suggestion)
        if prefix_suggestion else ""
    )
    remedy = discontinued_login_remedy(provider) if getattr(classified, "is_auth", False) else ""
    if remedy:
        key = "explainer.failure.auth_discontinued"
    relogin = oauth_relogin_command(provider) if key == _AUTH_COPY["oauth"] else ""
    body = _copy(key, lang=lang, label=label, model=model, home=display_hermes_home(), prefix_hint=prefix_hint,
             relogin=relogin, remedy=remedy)
    return _copy("explainer.failure.with_provider_detail", lang=lang, body=body, summary=summary)


def content_policy_copy(*, label: str, summary: str, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    return _copy("explainer.failure.content_policy", lang=lang, label=label, summary=summary)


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
