"""User-facing copy for gateway refusals and session-level failures.

One place for the sentences the TUI, Desktop and dashboard print verbatim, so the
"what happened / what to do" shape stays consistent and the slash commands cited
(`/model`, `/new`, `/sessions`, `/retry`) exist on EVERY client this gateway serves (TUI,
Desktop, dashboard) — no client-only forms (`/sessions new`, `/setup`) and no single-surface
gestures stated as fact (Ctrl+C is copy on Desktop). Lead phrases that clients pattern-match
on (``Session busy``) are part of the wire contract — keep them.
"""

from __future__ import annotations

from typing import Any

from agent.redact import redact_for_egress
from persistence import StoreContention

# Provider-layer failure codes → (title, hint). Codes are ``agent.error_classifier.FailoverReason``
# values carried in ``error_surface.code``; anything unlisted falls back on the layer table.
_TURN_ERROR_CODE_COPY: dict[str, tuple[str, str]] = {
    "auth": ("The model provider rejected the API key", "Fix the key with /model, then /retry."),
    "auth_permanent": ("The model provider rejected the API key", "Fix the key with /model, then /retry."),
    "billing": ("The model provider reports no credit left", "Top up the account or switch with /model."),
    "billing_unverified": ("The model provider reports no credit left", "Top up the account or switch with /model."),
    "rate_limit": ("The model provider is rate-limiting requests", "Wait a moment, then /retry."),
    "upstream_rate_limit": ("The model provider is rate-limiting requests", "Wait a moment, then /retry."),
    "upstream_blocked": ("A firewall/CDN in front of the model provider blocked the request", "Set a User-Agent via the provider's extra_headers, or switch with /model."),
    "region_blocked": ("The model provider does not serve requests from your region", "Switch provider or model with /model."),
    "overloaded": ("The model provider is overloaded", "Wait a moment, then /retry."),
    "server_error": ("The model provider had an internal error", "Wait a moment, then /retry."),
    "timeout": ("The model provider did not answer in time", "Try /retry; if it keeps happening, switch with /model."),
    "context_overflow": ("The conversation is too long for this model", "Run /compress, then /retry."),
    "payload_too_large": ("The request was too large for this model", "Run /compress, then /retry."),
    "model_not_found": ("The model provider does not know this model", "Pick another model with /model."),
    "content_policy_blocked": ("The model provider refused this request (content policy)", "Rephrase and send again."),
    "provider_policy_blocked": ("The model provider refused this request (account policy)", "Switch with /model."),
    "data_policy_denied": ("This model may train on your data, and this chat holds a connected-app result",
                           "Switch to a no-training model with /model, or start a new chat with /new."),
    "guardrail_blocked": ("The model provider's prompt-injection guardrail blocked the request (not your key)",
                          "Change the guardrail to Redact or Flag in the provider's settings, or switch with /model."),
    "format_error": ("The model provider rejected the request format", "Try /retry; if it persists, switch with /model."),
    # The managed local model server (llama.cpp) is starting, switched off, or missing.
    "local_runtime_unavailable": ("The local model server is not running",
                                  "Try /retry once it is up, or switch with /model."),
    "ssl_cert_verification": ("The connection to the model provider could not be verified (TLS)",
                              "Check the endpoint's certificate, then /retry."),
}

_TURN_ERROR_LAYER_COPY: dict[str, tuple[str, str]] = {
    "auth": ("The model provider rejected the credentials", "Fix them with /model, then /retry."),
    "billing": ("The model provider reports no credit left", "Top up the account or switch with /model."),
    "endpoint": ("Your custom model endpoint did not answer", "Check the endpoint is running, then /retry."),
    "streaming": ("The connection to the model provider dropped mid-reply", "Send /retry."),
    "disk": ("The disk is full, so Hermes could not save the turn", "Free some space, then /retry."),
    "gateway": ("Hermes hit an internal error while running this turn", "Send /retry; type /logs for the trace."),
    "provider": ("The model provider returned an error", "Send /retry, or switch with /model."),
}

# Next step when the failure is not worth a retry (``recoverable`` false, or the surface says
# ``retryable: false``), for codes whose retry hint cannot be reworded mechanically.
_TURN_ERROR_NO_RETRY_HINT: dict[str, str] = {
    "local_runtime_unavailable": ("Install or start the local runtime (Hermes desktop app, or `hermes model` → "
                                  "Local models), or switch with /model."),
}

_TURN_ERROR_DEFAULT = ("The request failed", "Send /retry, or switch with /model.")

_DETAIL_LIMIT = 400


def safe_error_text(error: Any) -> str:
    """An error's text as a client, stderr or the crash log may show it. Provider and connection errors quote
    request URLs, headers and keys back, so secrets are hidden even with ``security.redact_secrets`` off."""
    return redact_for_egress(error, urls=True, keep_phone_numbers=True)


def _identity(surface: dict | None) -> str:
    provider = str((surface or {}).get("provider") or "").strip()
    return f" ({provider})" if provider else ""


def turn_error_title(surface: dict | None) -> str:
    """Plain title for a failed turn, picked from ``error_surface`` code then layer."""
    surface = surface if isinstance(surface, dict) else {}
    title, _ = _TURN_ERROR_CODE_COPY.get(str(surface.get("code") or "")) \
        or _TURN_ERROR_LAYER_COPY.get(str(surface.get("layer") or "")) or _TURN_ERROR_DEFAULT
    return f"{title}{_identity(surface)}"


def turn_error_hint(surface: dict | None, recoverable: bool = True) -> str:
    surface = surface if isinstance(surface, dict) else {}
    code = str(surface.get("code") or "")
    _, hint = _TURN_ERROR_CODE_COPY.get(code) \
        or _TURN_ERROR_LAYER_COPY.get(str(surface.get("layer") or "")) or _TURN_ERROR_DEFAULT
    if code in _TURN_ERROR_NO_RETRY_HINT and (not recoverable or surface.get("retryable") is False):
        return _TURN_ERROR_NO_RETRY_HINT[code]
    return hint if recoverable else hint.replace("Send /retry", "Pick another model with /model")


def turn_error_text(error: Any, surface: dict | None = None, *, recoverable: bool = True) -> str:
    """The assistant-slot text for a turn that produced no reply: title, what it means for the
    user, the raw provider detail on its own dimmed-able line, and the next step."""
    detail = " ".join(safe_error_text(error).split())
    if len(detail) > _DETAIL_LIMIT:
        detail = detail[:_DETAIL_LIMIT - 1] + "…"
    lines = [f"{turn_error_title(surface)}. Your message was not answered."]
    if detail:
        lines.append(f"Details: {detail}")
    lines.append(turn_error_hint(surface, recoverable))
    return "\n".join(lines)


def busy_message(command: str, compressing: bool = False) -> str:
    """4009 refusal for a history-mutating command while a reply is streaming. There is no
    ``/interrupt`` slash command on any client: Desktop has a Stop button, the terminal TUI uses
    Ctrl+C — name both without assuming which one the reader has. A manual /compress also holds
    the session busy, but nothing is replying and Stop does not end it: say to wait instead."""
    if compressing:
        return f"session busy — a /compress is running; run /{command.lstrip('/')} when it finishes."
    return (f"session busy — Hermes is still replying. Stop the current reply first (Stop button, "
            f"or Ctrl+C in a terminal), then run /{command.lstrip('/')}.")


# Prefixes of the TimeoutErrors raised by ``hermes_cli.auth._auth_store_lock`` (profile
# auth.json) and ``hermes_cli.auth_nous._nous_shared_store_lock`` (cross-profile shared store)
# when the advisory lock times out (#124533). Both sit on the assistant-init path
# (``resolve_nous_access_token`` acquires the shared lock inside the profile lock), and init
# died on lock contention there — the generic /model /setup hints would send the user
# debugging credentials that are perfectly fine.
_AUTH_LOCK_TIMEOUT_PREFIXES = (
    "Timed out waiting for auth store lock",
    "Timed out waiting for shared Nous auth lock",
)


def agent_init_failed_message(exc: Any) -> str:
    from hermes_cli.auth_constants import CLI_LOGIN_REFUSAL_CODES, AuthError

    if isinstance(exc, AuthError) and exc.code in CLI_LOGIN_REFUSAL_CODES:
        # A CLI provider's own refusal (not installed, every pooled login signed out) names its fix; "/model or
        # `hermes setup`" after it would point away from the install or sign-in step.
        return str(exc)
    detail = str(exc).rstrip(". ")  # resolver messages end in a sentence; no ".." before the hint
    if any(prefix in detail for prefix in _AUTH_LOCK_TIMEOUT_PREFIXES):
        return (f"Hermes could not start the assistant for this session. Details: {detail}. "
                "Wait for the other process to release the lock (or exit it — check for a running "
                "dashboard or background hermes process), then retry.")
    return (f"Hermes could not start the assistant for this session. Details: {detail}. "
            "Check the model and provider with /model, or run `hermes setup` in a terminal to reconfigure.")


AGENT_STILL_STARTING = (
    "Hermes is still starting this session (loading tools), so this command could not run yet. "
    "Wait for the status bar to show ready and try again.")

# A deferred build that finished WITHOUT attaching an agent (its session record was replaced or
# closed while it ran) leaves ``agent_ready`` set and ``agent`` None; this is the recorded cause.
AGENT_BUILD_ABANDONED = "agent build aborted: the session was closed or replaced before the build finished"
# Turn refusal when the record still has no agent at admission time (reason unknown).
AGENT_MISSING_FOR_TURN = (
    "Hermes could not start the assistant for this session, so your message was not run. "
    "Reopen the session (or start a new one with /new) and send it again.")


def resume_failed_message(exc: Any) -> str:
    detail = safe_error_text(exc)
    if isinstance(exc, StoreContention):
        return (f"Could not reopen that session because its storage is busy. Details: {detail}. "
                "Wait a moment, then retry reopening the same session.")
    return (f"Could not reopen that session (its transcript could not be read). Details: {detail}. "
            "Start a new session (/new), or pick another from /sessions.")
