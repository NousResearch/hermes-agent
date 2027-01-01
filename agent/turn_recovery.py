"""Recovery-branch handlers for the conversation turn's inner retry loop.

When the model call raises, one-shot recovery chains run before the generic retry/backoff
path. Handlers return ``True`` (request repaired in place; loop ``continue``s with the same
``retry_count``) or ``False`` (fall through). Guards live on ``TurnRetryState``; handlers
mutate ``agent`` / ``messages`` / ``api_messages`` in place. Logger name stays
``agent.conversation_loop`` (caplog pins); that module is only imported lazily (cycle + patch sites).
"""

from __future__ import annotations

import logging
import locale
import math
import os
import re
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Literal, Optional

from agent.compaction.conversation_compression import COMPRESSION_RETRY_CONTEXT_REDUCED_STATUS_TEMPLATE
from agent.audio_eviction_policy import recover_audio_too_large
from agent.image_count_limit import recover_image_count_rejection
from agent.image_replay import recover_replay_too_large
from agent.native_video import recover_video_refused
from agent.credential_auth_recovery import key_was_judged, refresh_after_401
from agent.fast_mode import fast_mode_unprovisioned, mark_fast_mode_unavailable
from agent.model_metadata import is_output_cap_error, parse_available_output_tokens_from_error
from agent.compaction.modes.native import is_native_compaction_rejection, native_compaction_enabled
from agent.retry_utils import (
    is_zai_coding_overload_error, provider_retry_after_seconds, zai_coding_overload_retry_ceiling,
)
from agent.error_classifier import CONTEXT_PRESSURE_REASONS, FailoverReason, _extract_status_code, classify_api_error
from agent.error_surface import auth_kind
from agent.fallback_cooldown import claim_primary_retry
from agent.post_fallback_transition import FallbackResume, PostFallbackTransition, activate_fallback_transition
from agent.message_sanitization import (
    _looks_like_corrupt_image_rejection, _looks_like_image_content_rejection, _messages_carry_images,
    _sanitize_messages_non_ascii, _sanitize_messages_surrogates, _sanitize_structure_non_ascii,
    _sanitize_structure_surrogates, _strip_non_ascii, _uncommon_format_inline_image,
    _undecodable_inline_image, record_reasoning_field_rejection, strip_request_images,
)
from agent.transports.chat_completions import failed_finish_reason
from agent.thinking_timeout_guidance import build_thinking_timeout_guidance, is_thinking_timeout
from agent.vision_message_prep import _provider_model_key
from agent.turn_failure_copy import (
    _NONRETRYABLE_LABELS, _REASON_EXTRA_LINES, CONTENT_POLICY_NEXT_STEPS, content_policy_copy, exhausted_copy, limit_reset_copy, nonretryable_copy,
    discontinued_login_remedy, oauth_relogin_command, provider_label_for, typed_endpoint_needs_key,
)
from agent.turn_overflow import _LONG_CONTEXT_TIER_CAP, _cap_long_context_tier, compaction_disabled_result
from agent.route_verdicts import route_visit
from agent.turn_interrupt_exit import end_turn_on_compression_interrupt, is_interrupt_requested, restart_after_compression
from agent.turn_retry_state import TurnRetryState
from agent.turn_surface_tools import request_tools
from agent.turn_recovery_codex import (
    _codex_soft_failure_error, _is_codex_token_expired, _is_xai_bad_credentials_403, _recover_stale_codex_reasoning,
)
from hermes_constants import display_hermes_home
from utils import base_url_host_matches
from utils.booleans import parse_bool

logger = logging.getLogger("agent.conversation_loop")


def _runtime_uses_ascii_encoding() -> bool:
    """Return whether the process genuinely needs an ASCII-only request fallback."""
    encoding = locale.getpreferredencoding(False).strip().lower().replace("_", "-")
    return encoding in {"ascii", "us-ascii", "ansi-x3.4-1968"}


def _vlines(agent: Any, *lines: str) -> None:
    """Force-``_vprint`` each line prefixed with ``agent.log_prefix``."""
    for line in lines:
        agent._vprint(f"{agent.log_prefix}{line}", force=True, diagnostic=True)


def _plines(agent: Any, *lines: str) -> None:
    """``print`` each line prefixed with ``agent.log_prefix``."""
    from gateway.warning_notifications import render_notification
    render_notification(
        lambda: [print(f"{agent.log_prefix}{line}") for line in lines],
        platform=getattr(agent, "_notification_platform", getattr(agent, "platform", "cli")),
        user_config=getattr(agent, "_notification_config", None))


def _blines(agent: Any, *lines: str) -> None:
    """``_buffer_vprint`` each line (surfaces only if every retry+fallback exhausts)."""
    for line in lines:
        agent._buffer_vprint(line)


def _pool_may_recover_from_rate_limit(pool, model: Optional[str] = None) -> bool:
    """Wait for credential-pool rotation (True) or fall back to ``fallback_model`` (False) after a 429.

    Rotation only helps when the pool has somewhere to go; a single-credential pool would retry the same quota.
    Asked for the failing *model*: a cooldown another model left on an entry does not stop it serving this one,
    and the model-blind answer sent the turn to the fallback while a healthy entry sat idle (#120216).

    See issues #11314 and #13636.
    """
    return pool is not None and pool.has_available(model=model) and len(pool.candidates()) > 1


def _image_error_max_dimension(error: Exception) -> Optional[int]:
    """Extract a provider-reported image dimension ceiling, if present."""
    parts = []
    for value in (error, getattr(error, "message", None), getattr(error, "body", None)):
        with suppress(Exception):
            parts.append(str(value) if value else "")
    text = " ".join(parts).lower()
    if "patches after processing" in text:
        # OpenAI Codex Responses reports a tile-patch budget (ceil(w/32)×ceil(h/32)) instead of a pixel ceiling.
        # A square image is the worst case, so a per-side cap of isqrt(limit)*32 px keeps isqrt(limit)² ≤ limit:
        # 5536 px for the 30000-patch ceiling, where the caller's 8000 px default would skip a 6000 px image (#106337).
        match = re.search(r"exceeding the limit of\s*(\d{2,7})", text)
        ceiling = math.isqrt(int(match.group(1))) * 32 if match else 0
    elif "image" in text and "dimension" in text:
        match = re.search(r"max allowed size(?:\s+for [^:]+)?:\s*(\d{3,5})\s*pixels?", text)
        ceiling = int(match.group(1)) if match else 0
    else:
        return None
    return ceiling if 512 <= ceiling <= 8000 else None


def _try_refresh_nous_paid_entitlement_credentials(agent) -> bool:
    """Refresh Nous runtime credentials after a fresh paid-entitlement check."""
    try:
        from hermes_cli.nous_account import get_nous_portal_account_info

        if get_nous_portal_account_info(force_fresh=True).paid_service_access is not True:
            return False
        return agent._try_refresh_nous_client_credentials(force=True)
    except Exception:
        return False


def _repair_transport_credentials(agent: Any) -> bool:
    """Strip non-ASCII from ``_client_kwargs["default_headers"]`` and the API key.

    Non-ASCII in the key makes httpx fail encoding the Authorization header — the usual
    persistent cause of UnicodeEncodeError that survives message/tool sanitization (#6843,
    e.g. ʋ instead of v from a bad copy-paste). Entra ID bearer providers are callables
    minting ASCII JWTs; skip them (``_strip_non_ascii`` would crash). Returns True when
    either the headers or the key were repaired.
    """
    kwargs = getattr(agent, "_client_kwargs", None)
    kwargs = kwargs if isinstance(kwargs, dict) else {}
    headers, key = kwargs.get("default_headers"), agent.api_key
    repaired = bool(isinstance(headers, dict) and _sanitize_structure_non_ascii(headers))
    if not isinstance(key, str) or (clean := _strip_non_ascii(key)) == key:
        return repaired
    agent.api_key = kwargs["api_key"] = clean
    # The live client reads its own api_key copy on every request.
    if isinstance(getattr(agent.client, "api_key", None), str):
        agent.client.api_key = clean
    _vlines(
        agent,
        "⚠️  API key contained non-ASCII characters (bad copy-paste?) — stripped them. "
        "If auth fails, re-copy the key from your provider's dashboard.",
    )
    return True


def _recover_unicode_encode_error(
    agent: Any, api_error: Exception, messages: list[dict[str, Any]], api_messages: Any,
    api_kwargs: Any, active_system_prompt: Any,
) -> tuple[bool, Any]:
    """UnicodeEncodeError recovery: lone surrogates (clipboard paste) first, then an ASCII
    codec under a non-UTF-8 locale. Sanitizes in place; bounded by the caller's
    ``_unicode_sanitization_passes < 2`` guard (surrogate strip, then ASCII-only)."""
    error = str(api_error).lower()
    ascii_codec = "ascii" in error  # health: allow HX014 -- a local codec error, not an API error
    # health: allow HX014 -- a local codec error, not an API error
    surrogate_error = "surrogate" in error or ("'utf-8'" in error and not ascii_codec)
    # Sanitize canonical messages for surrogate recovery, but keep ASCII recovery
    # request-local: API copies may carry fields absent from the durable transcript.
    found = _sanitize_messages_surrogates(messages)
    found |= isinstance(api_messages, list) and _sanitize_messages_surrogates(api_messages)
    found |= isinstance(api_kwargs, dict) and _sanitize_structure_surrogates(api_kwargs)
    # Gate the retry on the error type (utf-8 refusing U+D800..U+DFFF), not on whether anything was found — a
    # new transformed field could slip through.
    if found or surrogate_error:
        if found:
            # In-place rewrites may have popped _DB_PERSISTED_MARKER off stamped live dicts;
            # force a full flush scan so the repaired rows are rewritten.
            agent._db_flush_scan_prefix = None
        agent._unicode_sanitization_passes += 1
        agent._buffer_vprint(
            "⚠️  Stripped invalid surrogate characters from messages. Retrying..."
            if found else
            "⚠️  Surrogate encoding error — retrying after full-payload sanitization..."
        )
        return True, active_system_prompt
    if not ascii_codec:
        return False, active_system_prompt

    # Error text is provider-controlled and can mention ``ascii`` even when the process sends UTF-8. In that
    # normal case do not rewrite conversation, tools, prompts, or prefill; only repair values that can poison an
    # ASCII transport header. If nothing was repaired, an identical retry cannot succeed.
    if not _runtime_uses_ascii_encoding():
        if not _repair_transport_credentials(agent):
            return False, active_system_prompt
        agent._unicode_sanitization_passes += 1
        _vlines(
            agent,
            "⚠️  Repaired non-ASCII request credentials/headers without changing conversation content. Retrying...",
        )
        return True, active_system_prompt

    # Strip the request-local api_messages (reused across retries). The failed attempt's api_kwargs is NOT
    # touched: build_api_request rebuilds it next iteration and ``sanitize_outbound_kwargs`` strips the whole
    # payload under ``_force_ascii_payload``, so always retry, even when the checks here find nothing.
    # Canonical agent state stays byte-stable.
    agent._force_ascii_payload = True
    stripped = isinstance(api_messages, list) and _sanitize_messages_non_ascii(api_messages)
    if isinstance(active_system_prompt, str):
        ascii_prompt = _strip_non_ascii(active_system_prompt)
        stripped |= ascii_prompt != active_system_prompt
        active_system_prompt = ascii_prompt
    stripped |= _repair_transport_credentials(agent)
    agent._unicode_sanitization_passes += 1
    _vlines(
        agent,
        "⚠️  System encoding is ASCII — stripped non-ASCII characters from request payload. Retrying..."
        if stripped else
        "⚠️  System encoding is ASCII — enabling full-payload sanitization for retry...",
    )
    return True, active_system_prompt


def _strip_request_images_and_retry(agent: Any, api_messages: Any) -> bool:
    """Strip image parts from the per-call ``api_messages`` copy; True if anything was removed.

    Shared by the corrupt-image recoveries: a bad payload says nothing about the model, so it
    is stripped for this attempt only and the model is never recorded as image-rejecting. Narrowest cut
    first: damaged bytes, then formats many providers refuse, then every image, ending at text-only."""
    if strip_request_images(agent, api_messages, only=_undecodable_inline_image):
        note = "Retrying without damaged image data; other attachments are unchanged."
    elif strip_request_images(agent, api_messages, only=_uncommon_format_inline_image):
        note = "Retrying without images in a format this provider may not accept; other attachments are unchanged."
    elif strip_request_images(agent, api_messages):
        note = "Provider rejected a corrupted image — stripped images from the retry payload and retrying..."
    else:
        return False
    _vlines(agent, f"⚠️  {note}")
    return True


def _error_text(api_error: Exception) -> str:
    """The provider's body, else its message, else the exception text."""
    try:
        return str(getattr(api_error, "body", None) or getattr(api_error, "message", None) or str(api_error))
    except Exception:
        logger.debug("API error text unavailable", exc_info=True)
        return ""


def _recover_rejected_image(agent: Any, err_body: str, messages: list[dict[str, Any]], api_messages: Any) -> bool:
    """Some providers 4xx on image_url content (English phrase match; extend it). Send-path only: a rejection
    says what THIS model accepts, not what the conversation holds, so canonical history keeps every image for a
    later switch to a vision model."""
    if _looks_like_corrupt_image_rejection(err_body):
        # A bad payload says nothing about the model's capability: strip this attempt only and leave the model
        # unmarked. Retry only if something was stripped, or a text-only request would loop on the same error.
        return _strip_request_images_and_retry(agent, api_messages)
    # Guarded PER MODEL, not by a turn-global flag: in a fallback chain the next model can reject images too.
    # A request with no image never marks: a 4xx body can echo the user's own text ("X is not a multimodal
    # model"), and a wrong mark blinds a vision model until /new.
    model_key = _provider_model_key(agent)
    if (
        model_key in agent._image_rejecting_models
        or not _looks_like_image_content_rejection(err_body)
        or not _messages_carry_images(api_messages or messages)
    ):
        return False
    # The retry re-enters build_api_request, which strips images from this model's requests only.
    agent._image_rejecting_models.add(model_key)
    _vlines(agent, "⚠️  Server rejected image content — sending text only to this model; images stay in the session history.")
    return True


def _recover_rejected_reasoning_field(agent: Any, err_body: str, api_messages: Any, api_kwargs: Any) -> bool:
    """A strict schema rejected a replayed reasoning key BY NAME: record it per (provider, host, model) and retry;
    build_api_request re-shapes api_messages without it. An unnamed upstream error never counts, and a key already
    recorded falls through to normal handling (no loop)."""
    sent = api_kwargs.get("messages") if isinstance(api_kwargs, dict) else None
    fields = record_reasoning_field_rejection(agent, err_body, sent or api_messages)
    if fields:
        _vlines(agent, f"⚠️  {agent.model} rejected replayed {', '.join(sorted(fields))} — retrying without it for this model.")
    return bool(fields)


def _fall_back_to_converse(agent: Any, api_error: Exception) -> bool:
    """The AnthropicBedrock SDK raises "Unexpected event order" when Bedrock errors before message_start: use
    native Converse for this session."""
    if not (
        isinstance(api_error, RuntimeError)
        # health: allow HX014 -- an SDK streaming bug raised locally, not an API error the classifier knows
        and "unexpected event order" in str(api_error).lower()
        and agent.provider == "bedrock"
        and agent.api_mode == "anthropic_messages"
        and not getattr(agent, "_bedrock_converse_fallback_attempted", False)
    ):
        return False
    agent._bedrock_converse_fallback_attempted = True
    agent.api_mode = "bedrock_converse"
    agent._bedrock_region = getattr(agent, "_bedrock_region", None) or "us-east-1"
    agent.client = None  # Drop the AnthropicBedrock client
    agent._client_kwargs = {}
    _vlines(agent, "⚠️  AnthropicBedrock SDK streaming failed — falling back to native Converse API for this session.")
    return True


def recover_before_classification(
    agent: Any, api_error: Exception, *, messages: list[dict[str, Any]], api_messages: Any,
    api_kwargs: Any, active_system_prompt: Any,
) -> tuple[bool, Any]:
    """Recovery branches that run BEFORE ``classify_api_error``: UnicodeEncodeError
    sanitization, Anthropic fast mode with no capacity (drop ``speed`` for that model),
    provider image-content rejection, an unknown-field rejection naming a replayed reasoning key,
    and the Bedrock AnthropicBedrock SDK streaming fallback. Returns ``(retry_now,
    active_system_prompt)``; the prompt may be ASCII-sanitized in place."""
    if isinstance(api_error, UnicodeEncodeError) and getattr(agent, '_unicode_sanitization_passes', 0) < 2:
        recovered, active_system_prompt = _recover_unicode_encode_error(
            agent, api_error, messages, api_messages, api_kwargs, active_system_prompt
        )
        if recovered:
            return True, active_system_prompt

    # Anthropic fast mode with no capacity: a 429 whose fast-mode limit header is 0 can never
    # succeed at fast speed, and it says nothing about the key's standard-speed limits. Stop
    # sending ``speed`` to this model and retry now, before credential rotation benches the key.
    if fast_mode_unprovisioned(api_error, api_kwargs) and mark_fast_mode_unavailable(agent):
        _vlines(agent, f"⚠️  Fast mode isn't available for {agent.model} on this Anthropic organization — using standard speed for this session, retrying...")
        logger.warning("%sFast mode: %s has a fast-mode limit of 0; standard speed for this session", agent.log_prefix, agent.model)
        return True, active_system_prompt

    # health: allow HX014 -- these repairs run before classify_api_error, on the rejected request itself
    status = getattr(api_error, "status_code", None)
    # 4xx-only gate: 5xx/timeouts are transient and take the retry path.
    if status is None or 400 <= int(status) < 500:
        err_body = _error_text(api_error)
        if _recover_rejected_image(agent, err_body, messages, api_messages) or _recover_rejected_reasoning_field(
            agent, err_body, api_messages, api_kwargs,
        ):
            return True, active_system_prompt
    return _fall_back_to_converse(agent, api_error), active_system_prompt


def _print_nous_401_diagnostics(agent: Any, api_error: Exception) -> None:
    """Nous 401 that survived a credential refresh: likely Portal OAuth expired/revoked,
    no credits, or agent key blocked."""
    from agent.conversation_loop import _print_nous_entitlement_guidance
    _plines(agent, "🔐 Nous 401 — Portal authentication failed.")
    body = getattr(api_error, "body", None) or getattr(api_error, "response", None)
    if body is not None and (body_text := str(body)[:200]):
        _plines(agent, f"   Response: {body_text}")
    with suppress(Exception):
        from hermes_cli.anon_auth import is_anonymous_agent
        if is_anonymous_agent(agent):
            # The free tier has no credits, no agent key and no auth.json to inspect: its session
            # ended and could not be replaced. The two doors are a sign-in or another provider.
            _plines(agent, "   Your session ended and Hermes couldn't start a new one.",
                    "   Sign in with a Nous account (it's free), or switch providers with /model.")
            return
    if not _print_nous_entitlement_guidance(agent, "Nous model access"):
        _plines(agent, "   Most likely: Portal OAuth expired, account out of credits, or agent key revoked.")
    _plines(
        agent,
        "   Troubleshooting:",
        "     • Re-authenticate: hermes auth add nous",
        "     • Check credits / billing: https://portal.nousresearch.com",
        f"     • Verify stored credentials: {display_hermes_home()}/auth.json",
        "     • Switch providers temporarily: /model <model> --provider openrouter",
    )


def _print_anthropic_401_diagnostics(agent: Any, key: Any) -> None:
    """Anthropic 401 that survived a credential refresh: show auth method + fixes."""
    from agent.credential_source import anthropic_auth_method_lines
    _plines(agent, "🔐 Anthropic 401 — authentication failed.")
    _plines(agent, *anthropic_auth_method_lines(key))
    if callable(key) and not isinstance(key, str):
        # A callable key never came from ANTHROPIC_TOKEN / ANTHROPIC_API_KEY or `hermes auth`:
        # pointing at those would send the user to credentials this provider does not read.
        return
    _dhh = display_hermes_home()
    _plines(
        agent,
        "   Troubleshooting:",
        f"     • Check ANTHROPIC_TOKEN in {_dhh}/.env for Hermes-managed OAuth/setup tokens",
        f"     • Check ANTHROPIC_API_KEY in {_dhh}/.env for API keys or legacy token values",
        "     • For API keys: verify at https://platform.claude.com/settings/keys",
        "     • Hermes login (OAuth): run 'hermes auth add anthropic' to sign in again, then retry",
        "     • Inspect what Hermes holds: hermes auth list anthropic",
        "     • Legacy cleanup: hermes config unset ANTHROPIC_TOKEN",
        "     • Clear stale keys: hermes config unset ANTHROPIC_API_KEY",
    )


def _refresh_credentials_after_401(
    agent: Any, api_error: Exception, _retry: TurnRetryState, status_code: Optional[int]
) -> bool:
    """The one-shot credential refresh on a 401 (``credential_auth_recovery.refresh_after_401``), with its
    status lines and the nous/anthropic diagnostics shown to the user. True: retry the call."""
    outcome = refresh_after_401(agent, api_error, _retry, status_code)
    for kind, text in outcome.notes:
        _AUTH_REFRESH_NOTES[kind](agent, api_error, text)
    return outcome.refreshed


_AUTH_REFRESH_NOTES = {
    "status": lambda agent, api_error, text: agent._buffer_vprint(text),
    "print": lambda agent, api_error, text: _plines(agent, text),
    "nous_401": lambda agent, api_error, text: _print_nous_401_diagnostics(agent, api_error),
    "anthropic_401": lambda agent, api_error, text: _print_anthropic_401_diagnostics(agent, agent._anthropic_api_key),
}


def _suppress_rejected_thinking(agent: Any, api_messages: Any) -> None:
    """Upstream mutation can invalidate a thinking signature. Native Anthropic has multiple replay carriers and
    preserved historical blocks, so suppress the rejected opaque blocks across all carriers and persist that
    suppression. Other transports drop reasoning_details only; Chat Completions also persists which sealed
    entries were refused."""
    from agent.anthropic_thinking_replay import (
        drop_rejected_details, remember_rejected_thinking, tracks_rejected_thinking)

    if tracks_rejected_thinking(agent):
        removed = remember_rejected_thinking(agent, api_messages)
        detail = "suppressed rejected Anthropic replay blocks"
    else:
        removed = drop_rejected_details(agent, api_messages)
        detail = "stripped reasoning_details"
    _vlines(agent, f"⚠️  Thinking block signature invalid, {detail} and retrying...")
    logger.warning(
        "%sThinking block signature recovery: %s from %d carrier/message(s) (canonical messages unchanged)",
        agent.log_prefix, detail, removed,
    )


def _recover_native_compaction_rejection(agent: Any, api_error: Exception, classified: Any, _retry: TurnRetryState) -> bool:
    """Turn native compaction off for this route, once per visit. A live config reload must not erase a rejection
    or turn it into a profile opt-out."""
    if (
        agent.api_mode != "codex_responses"
        or _retry.native_compaction_reject_retry_visit == route_visit(agent)
        or not native_compaction_enabled(agent)
        or not is_native_compaction_rejection(api_error, classified.status_code)
    ):
        return False
    _retry.native_compaction_reject_retry_visit = route_visit(agent)
    agent._native_compaction_rejected = True
    _vlines(
        agent,
        "⚠️  Provider rejected native compaction (context_management) — disabled for this route, "
        "local compression stays active. Retrying...",
    )
    logger.warning("%sNative compaction rejection recovery: disabled codex_responses_native for this route and retrying",
                   agent.log_prefix)
    return True


def _strip_tool_schema_grammar(agent: Any) -> bool:
    """llama.cpp ``json-schema-to-grammar`` rejects regex escapes and most ``format`` values: strip
    ``pattern``/``format`` from ``agent.tools``. False when there was nothing to strip (a retry would loop)."""
    try:
        from tools.schema_sanitizer import strip_pattern_and_format
        _, stripped = strip_pattern_and_format(request_tools(agent, agent.tools))
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("%sllama.cpp grammar recovery: strip helper failed: %s", agent.log_prefix, exc, exc_info=True)
        stripped = 0
    if not stripped:
        logger.warning("%sllama.cpp grammar error but no pattern/format keywords to strip — falling through to normal retry",
                       agent.log_prefix)
        return False
    _vlines(agent, f"⚠️  llama.cpp rejected tool schema grammar — stripped {stripped} pattern/format keyword(s), retrying...")
    logger.warning("%sllama.cpp grammar recovery: stripped %d pattern/format keyword(s) from tool schemas",
                   agent.log_prefix, stripped)
    return True


def _recover_format_errors(
    agent: Any, api_error: Exception, classified: Any, _retry: TurnRetryState,
    messages: list[dict[str, Any]], api_messages: Any,
) -> bool:
    """One-shot format-recovery strips: thinking-signature → invalid-encrypted-content
    replay disable → native-compaction reject → llama.cpp grammar strip. Returns True when
    the request was repaired and should be retried."""
    if classified.reason == FailoverReason.thinking_signature and not _retry.thinking_sig_retry_attempted:
        _retry.thinking_sig_retry_attempted = True
        _suppress_rejected_thinking(agent, api_messages)
        return True
    # 400 ``invalid_encrypted_content`` on a stale ``codex_reasoning_items`` blob (the 401
    # ``token_expired`` twin is taken ahead of the credential pool in the caller).
    if classified.reason == FailoverReason.invalid_encrypted_content and _recover_stale_codex_reasoning(
        agent, _retry, messages, api_messages
    ):
        return True
    if _recover_native_compaction_rejection(agent, api_error, classified, _retry):
        return True
    if classified.reason == FailoverReason.llama_cpp_grammar_pattern and not _retry.llama_cpp_grammar_retry_attempted:
        _retry.llama_cpp_grammar_retry_attempted = True
        return _strip_tool_schema_grammar(agent)
    return False


_WELCOME_ROUTE_HEAL_COPY = {
    "anon_on_paid_host": "Reconnected to the free model's own route.",
    "named_on_welcome_host": "Reconnected to your Nous account's own route.",
    "session_expired": "Renewed the connection to the free model.",
}


def _recover_welcome_tier(agent: Any, classified: Any, _retry: TurnRetryState) -> bool:
    """Two one-shot repairs for the Nous free tier, both silent on the wire and named once in chat.

    ``model_not_free``: the session asked the welcome host for a model it does not serve; move
    to the first alternate the gateway named (its own model) and retry, instead of failing the
    turn. ``anon_on_paid_host`` / ``named_on_welcome_host``: this process is pointed at the other
    identity's host (a stale route); re-read the credentials, which heals the URL, and retry. The
    refresh reports False when the store yields the same route, so a user-set
    ``NOUS_INFERENCE_BASE_URL`` falls straight through to the terminal copy. ``session_expired``
    (403 ``invalid jwt``): the same forced refresh re-exchanges the free credential."""
    ctx = _classified_context(classified)
    refusal = ctx.get("welcome_refusal")
    if isinstance(refusal, dict) and refusal.get("reason") == "model_not_free" and not _retry.welcome_model_switch_attempted:
        _retry.welcome_model_switch_attempted = True
        requested = str(agent.model or "")
        target = next((a for a in refusal.get("alternates") or [] if isinstance(a, str) and a), None)
        if target and target != requested:
            try:
                agent.model = target
                agent._nous_model_switch = (requested, target)
            except Exception:
                return False
            _vlines(agent, f"↪️  {requested} isn't available without signing in; using {target} for now. Retrying...")
            logger.info("%sNous free tier: moved %s -> %s after model_not_free", agent.log_prefix, requested, target)
            return True
    route = ctx.get("welcome_route")
    if route in _WELCOME_ROUTE_HEAL_COPY and not _retry.welcome_route_heal_attempted:
        _retry.welcome_route_heal_attempted = True
        try:
            healed = bool(agent._try_refresh_nous_client_credentials(force=True))
        except Exception:
            healed = False
        if healed:
            _vlines(agent, f"🔐 {_WELCOME_ROUTE_HEAL_COPY[route]} Retrying request...")
            return True
    return False


def _clamp_to_affordable_budget(agent: Any, api_error: Exception, classified: Any, _retry: TurnRetryState) -> bool:
    """A credit-limited 402 (OpenRouter: "...requested up to 65536 tokens, but can only afford
    56272") means the account has credit and the output cap was too large: retry ONCE with the
    cap lowered to the affordable budget instead of abandoning the provider as billing (#49769).
    Same budget parse as the auxiliary client's retry. The 402 itself says the request's cap
    exceeded the budget (which may be a boosted continuation cap above ``agent.max_tokens``),
    so a second credit-limited 402 on this call is genuine exhaustion."""
    if classified.reason != FailoverReason.billing or _retry.affordable_402_clamp_attempted:
        return False
    from agent.auxiliary_client import _affordable_max_tokens_from_error

    affordable = _affordable_max_tokens_from_error(api_error)
    if affordable is None:
        return False
    _retry.affordable_402_clamp_attempted = True
    agent._ephemeral_max_output_tokens = affordable
    _vlines(agent, f"💳 Credit balance covers fewer output tokens — retrying with max_tokens={affordable:,}...")
    logger.info("%sCredit-limited 402: retrying once with max_tokens=%d", agent.log_prefix, affordable)
    return True


def _reject_all_turns(agent: Any, api_error: Exception) -> bool:
    reject = getattr(agent._get_transport(), "reject_all_turns", None)
    return bool(reject(api_error)) if callable(reject) else False


def _classified_context(classified: Any) -> dict[str, Any]:
    """The classifier's own context, where ``_nous_welcome_tier`` parks ``welcome_refusal`` / ``welcome_route``.
    The turn's other context (``extract_api_error_context``) never carries them."""
    context = getattr(classified, "error_context", None)
    return context if isinstance(context, dict) else {}


def _pool_error_context(agent, classified: Any, error_context: Any) -> Any:
    """What the credential pool sees: a plan limit (usage-window 402) benches only the refused model on the
    credential, until its reset; every other failure passes the error context through unchanged."""
    context = _classified_context(classified)
    if not context.get("usage_window"):
        return {**(error_context or {}), **context} if context.get("model_credits") else error_context
    return {**(error_context if isinstance(error_context, dict) else {}), "usage_window": True,
            **_usage_window_reset_context(agent)}


def _fallback_on_usage_window() -> bool:
    """Whether the user opted in to switching providers on a usage-window 402."""
    try:
        from hermes_cli.config_schema import FallbackSection
        from hermes_cli.config_store import ConfigStore, OnReadError
        config = ConfigStore.active().read(on_error=OnReadError.RAISE, readonly=True)
        return FallbackSection.from_config(config).on_usage_window
    except Exception:
        logger.debug("Could not read usage-window fallback setting; keeping fallback off", exc_info=True)
        return False


def _usage_window_reset_context(agent) -> dict[str, float]:
    """``{"reset_at": epoch s}`` for a usage-window 402: when the refused allowance frees up, from the usage
    headers the 402 carried (the API's error body has no reset). Empty when the state names none, so the
    pool keeps its default bench."""
    try:
        from agent.credits_tracker import window_stop_resets_at_ms
        state = getattr(agent, "_credits_state", None)
        resets_ms = None if state is None else window_stop_resets_at_ms(state)
    except Exception:
        logger.debug("usage-window reset unavailable for the pool", exc_info=True)
        return {}
    return {"reset_at": resets_ms / 1000} if isinstance(resets_ms, (int, float)) and resets_ms > 0 else {}


def _recover_rejected_effort(agent, api_error, sent: dict) -> bool:
    """The rejected request carried an ENABLED config: the route refuses that reasoning level
    (#100536: ``reasoning.effort: max`` on a Responses relay). A rejection listing the levels it
    accepts (llama-server's chat template, #164122) gets the nearest one for this route; otherwise
    the reasoning fields are omitted (route default), since resending would 400 identically. True when
    the retry goes out at a listed level."""
    from agent.reasoning_effort import chat_endpoint_efforts, clamp_config_to_levels, rejection_listed_efforts

    # Only listed levels the request builder's entry clamp also keeps: one it remaps (a model's
    # declared or catalog list lacks it) would go out as the rejected level again.
    entry = chat_endpoint_efforts(agent.model, agent.base_url)
    levels = tuple(lv for lv in rejection_listed_efforts(str(api_error)) if lv in entry)
    clamped = clamp_config_to_levels(sent, levels)
    if clamped is not None and clamped is not sent:
        agent._reasoning_effort_levels = levels
        _vlines(agent, f"⚠️  {agent.model} rejects reasoning effort {sent['effort']} — using {clamped['effort']} (it accepts {', '.join(levels)}), retrying...")
        return True
    _drop_rejected_effort(agent, sent)
    return False


def _drop_rejected_effort(agent, sent: dict) -> None:
    """Omit the reasoning fields until the route changes (route default)."""
    agent._reasoning_effort_rejected = True
    _vlines(agent, f"⚠️  {agent.model} rejects reasoning effort {sent['effort']} — using the route's default until the route changes, retrying...")
    logger.warning("%sReasoning-effort recovery: dropping reasoning config for %s", agent.log_prefix, agent.model)


def _recover_reasoning_rejection(agent, api_error, _retry: TurnRetryState) -> bool:
    """The route rejected the reasoning config; repaired once per route visit.

    A rejected ENABLED level goes to ``_recover_rejected_effort``; when the retry at a level the route's own 400
    listed is refused too (a server listing a level its template then rejects), the reasoning fields are dropped
    once, so the turn answers instead of failing on the spent rung.

    A rejected disable is a reasoning-mandatory route (Nous Portal / OpenRouter, e.g. GLM-5.3) refusing
    ``reasoning: {enabled: false}``, or a chat-only relay refusing the ``reasoning_effort: none`` the
    title/continuation disable projects (#114460). The provider profile's catalog guard normally swallows the first,
    but a process that warmed its caps cache before the route flipped keeps sending it: never send a disable again on
    this route and queue a catalog refresh (no-op without a catalog)."""
    visit = route_visit(agent)
    sent = getattr(agent, "_wire_reasoning_config", None)
    if _retry.reasoning_mandatory_retry_visit == visit:
        # Only the retry this rung clamped onto a listed level: a floor-effort retry keeps main's verdict.
        if _retry.reasoning_clamp_visit != visit or _retry.reasoning_clamp_drop_visit == visit or not isinstance(sent, dict):
            return False
        _retry.reasoning_clamp_drop_visit = visit
        _drop_rejected_effort(agent, sent)
        return True
    _retry.reasoning_mandatory_retry_visit = visit
    if isinstance(sent, dict) and sent.get("enabled") is not False and sent.get("effort") not in (None, "none"):
        if _recover_rejected_effort(agent, api_error, sent):
            _retry.reasoning_clamp_visit = visit
        return True
    _step_off_reasoning_disable(agent, api_error)
    return True


def _step_off_reasoning_disable(agent, api_error) -> None:
    """"Reasoning is mandatory ... cannot be disabled" understands the field and refuses only the OFF: step up to the
    floor effort, the closest the route allows to what the user asked for. A relay that does not know the field at
    all gets the route default (a floor would 400 the same way)."""
    from agent.auxiliary_reasoning_floor import REASONING_FLOOR_EFFORT
    from agent.error_classifier import is_reasoning_required_rejection

    agent._reasoning_disable_rejected = True
    agent._reasoning_floor_required = is_reasoning_required_rejection(str(api_error))
    try:
        from hermes_cli.models_reasoning_caps import refresh_reasoning_caps_async
        refresh_reasoning_caps_async(agent.provider)
    except Exception:
        logger.debug("reasoning caps refresh not queued", exc_info=True)
    if agent._reasoning_floor_required:
        refused, used = "cannot disable reasoning", f"effort={REASONING_FLOOR_EFFORT}"
    else:
        refused, used = "rejects disabling reasoning", "the route's default"
    _vlines(agent, f"⚠️  {agent.model} {refused} — using {used} until the route changes, retrying...")
    logger.warning("%sReasoning-disable recovery: %s now uses %s", agent.log_prefix, agent.model, used)


def _recover_before_pool(
    agent: Any, api_error: Exception, classified: Any, _retry: TurnRetryState, messages: list[dict[str, Any]],
    api_messages: Any,
) -> bool:
    """The repairs that must not reach credential rotation, which would bench a healthy credential."""
    from agent.conversation_loop import _is_nous_inference_route

    # The 402 clamp keeps a credential with credit. A ``reasoning.context`` 400 is reasoning_mandatory, whose
    # rung drops the whole reasoning config; omit only the all_turns opt-in first.
    if _recover_welcome_tier(agent, classified, _retry) or _clamp_to_affordable_budget(
        agent, api_error, classified, _retry
    ) or (agent.api_mode == "codex_responses" and _reject_all_turns(agent, api_error)):
        return True
    # A route that refused the video file, or its size, gets frames instead.
    if recover_video_refused(agent, api_error):
        _vlines(agent, f"🎞️  {agent.model} did not accept the video file — sending frames instead and retrying...")
        return True
    # 401 ``token_expired`` with ``codex_reasoning_items`` is a stale replayed blob far more often than a dead bearer
    # (#88510): strip first; a real expiry pays one extra round-trip.
    if _is_codex_token_expired(agent, api_error) and _recover_stale_codex_reasoning(agent, _retry, messages, api_messages):
        return True
    if (
        classified.reason != FailoverReason.billing
        # A usage-window 402 is the plan's own limit: refreshing credentials cannot lift it.
        or _classified_context(classified).get("usage_window")
        or not _is_nous_inference_route(agent.provider or "", agent.base_url or "")
        or _retry.nous_paid_entitlement_refresh_attempted
    ):
        return False
    _retry.nous_paid_entitlement_refresh_attempted = True
    if not _try_refresh_nous_paid_entitlement_credentials(agent):
        return False
    _vlines(agent, "🔐 Nous paid access verified — refreshed runtime credentials and retrying request...")
    return True


def _shrink_oversized_images(agent: Any, api_error: Exception, _retry: TurnRetryState, api_messages: Any) -> bool:
    """Shrink oversized native image parts in place, once."""
    if _retry.image_shrink_retry_attempted:
        return False
    _retry.image_shrink_retry_attempted = True
    from agent.compaction.media import shrink_and_cache_image_parts
    if shrink_and_cache_image_parts(agent, api_messages, max_dimension=_image_error_max_dimension(api_error) or 8000):
        _vlines(agent, "📐 Image(s) exceeded provider size limit — shrank and retrying...")
        return True
    logger.info("image-shrink recovery: no data-URL image parts found or shrink didn't reduce size; surfacing original error.")
    return False


def _downgrade_tool_images(agent: Any, _retry: TurnRetryState, api_messages: Any) -> bool:
    """Strict OpenAI-spec providers 400 on list-type tool content: strip images, mark (provider, model), once."""
    if _retry.multimodal_tool_content_retry_attempted:
        return False
    _retry.multimodal_tool_content_retry_attempted = True
    if agent._try_strip_image_parts_from_tool_messages(api_messages):
        _vlines(agent, "📐 Provider rejected list-type tool content — downgraded screenshots to text and retrying...")
        return True
    logger.info("multimodal-tool-content recovery: no list-type tool messages with image parts found; surfacing original error.")
    return False


def _disable_oauth_1m_beta(agent: Any, _retry: TurnRetryState) -> bool:
    """Anthropic OAuth subscription rejected the 1M-context beta: disable it for this session and rebuild the
    client, once. Reactive so capable subscriptions keep 1M (#17680)."""
    if agent.api_mode != "anthropic_messages" or not agent._is_anthropic_oauth or _retry.oauth_1m_beta_retry_attempted:
        return False
    _retry.oauth_1m_beta_retry_attempted = True
    if getattr(agent, "_oauth_1m_beta_disabled", False):
        return False
    agent._oauth_1m_beta_disabled = True
    try:
        agent._anthropic_client.close()
    except Exception:
        logger.debug("closing the Anthropic client failed", exc_info=True)
    agent._rebuild_anthropic_client()
    _vlines(agent, "🔕 OAuth subscription doesn't support the 1M-context beta — disabled for this session and retrying...")
    return True


def _recover_by_reason(agent: Any, api_error: Exception, reason: Any, _retry: TurnRetryState, api_messages: Any) -> bool:
    """The one-shot repair the classified *reason* names. Only the per-call copy loses images; history keeps them."""
    if reason == FailoverReason.multimodal_tool_content_unsupported:
        return _downgrade_tool_images(agent, _retry, api_messages)
    if reason == FailoverReason.reasoning_mandatory:
        return _recover_reasoning_rejection(agent, api_error, _retry)
    if reason == FailoverReason.image_corrupt:
        return _strip_request_images_and_retry(agent, api_messages)
    if reason == FailoverReason.too_many_images:
        return bool(recover_image_count_rejection(agent, api_error, _retry, api_messages))
    if reason == FailoverReason.oauth_long_context_beta_forbidden:
        return _disable_oauth_1m_beta(agent, _retry)
    return False


def recover_after_classification(
    agent: Any, api_error: Exception, classified: Any, _retry: TurnRetryState, *,
    status_code: Optional[int], error_context: Any, messages: list[dict[str, Any]],
    api_messages: Any,
) -> tuple[bool, bool]:
    """One-shot recovery chain that runs AFTER ``classify_api_error`` and before the
    generic retry path. Order is load-bearing (each branch may ``return`` early):
    ``_recover_before_pool`` (welcome-tier repair → credit-limited 402 output-cap clamp → ``reasoning.context``
    opt-out → refused video file → Codex stale-reasoning strip on 401 ``token_expired`` → Nous paid-entitlement
    refresh) → credential-pool rotation → image shrink → older audio/video clips → ``_recover_by_reason`` →
    per-provider 401 credential refresh → format-recovery strips.
    Returns ``(retry_now, recovered_with_pool)``; the latter feeds the Nous rate-limit guard."""
    from agent.turn_api_error import recover_with_pool_unless_declined

    if _recover_before_pool(agent, api_error, classified, _retry, messages, api_messages):
        return True, False
    recovered_with_pool, _retry.has_retried_429 = recover_with_pool_unless_declined(
        agent, classified, _retry.has_retried_429, status_code=status_code,
        error_context=_pool_error_context(agent, classified, error_context))
    if recovered_with_pool:
        return True, recovered_with_pool
    if classified.reason == FailoverReason.image_too_large and _shrink_oversized_images(agent, api_error, _retry, api_messages):
        return True, recovered_with_pool
    # Over the request's decoded-audio cap (``audio_too_large``): retire older clips, retry once.
    # Over its body cap (413) because of clips re-sent from an earlier message: leave those out.
    if recover_audio_too_large(agent, api_error, api_messages, _retry) or recover_replay_too_large(agent, status_code, api_messages):
        _vlines(agent, "🎧 Request carried more audio or video than the provider allows — left out earlier clips and retrying...")
        return True, recovered_with_pool
    repaired = (
        _recover_by_reason(agent, api_error, classified.reason, _retry, api_messages)
        or (key_was_judged(classified) and _refresh_credentials_after_401(agent, api_error, _retry, status_code))
        or _recover_format_errors(agent, api_error, classified, _retry, messages, api_messages)
    )
    return bool(repaired), recovered_with_pool


def _failed_turn_result(final_response: str, messages: Any, api_call_count: int, error: str) -> dict[str, Any]:
    """Base failed-turn result dict shared by the two terminal paths."""
    return {
        "final_response": final_response, "messages": messages, "api_calls": api_call_count,
        "completed": False, "failed": True, "error": error,
    }


def settle_delivered_partial(agent: Any, messages: Any, current_turn_user_idx: Any) -> str:
    """Visible text already delivered this turn ("" when none), collapsing any continuation
    trail first so the terminal persist never keeps a dangling synthetic nudge (#119001).

    ``build_api_request`` resets ``_current_streamed_assistant_text`` per attempt, so after a
    mid-stream death + continuation + pre-stream error the live accumulator is empty and the
    fragment rows (now collapsed into one assistant row) are the only record.
    """
    from agent.turn_truncation import collapse_continuation_trail
    collapsed = collapse_continuation_trail(
        agent, messages, current_turn_user_idx, finish_reason="error",
    )
    live = getattr(agent, "_current_streamed_assistant_text", "")
    if isinstance(live, str) and live.strip():
        from agent.agent_runtime_helpers import strip_think_blocks
        return strip_think_blocks(agent, live).strip() or collapsed
    return collapsed


def _verdict_fields(classified: Any) -> dict[str, Any]:
    """The classifier's reason, so callers (kanban worker in cli.py) can tell a quota wall from a task failure, and
    its own retry verdict, which UI surfaces use rather than the reason string."""
    return {"failure_reason": classified.reason.value, "failure_retryable": bool(classified.retryable)}


def _keep_delivered_partial(result: dict[str, Any], error_summary: str, delivered: str) -> None:
    """Text already shown before the failure stays the reply, in front of the error copy (#119001). ``partial``
    makes the gateway emit ``payload.partial`` and surfaces retain the bubble instead of clearing it.
    ``final_response`` must stay distinct from ``error`` — that inequality is the retention contract."""
    shown = (delivered or "").strip()
    if shown and shown != (error_summary or "").strip():
        result["final_response"] = f"{shown}\n\n{result['final_response']}"
        result["partial"] = True


def record_answer_text(agent: Any, result: dict[str, Any], written: str) -> dict[str, Any]:
    """Keep what the model wrote before the provider failed as ``answer_text``, apart from the failure
    copy in ``final_response``: a public PR comment posts the one and never the other. ``written`` is the
    text already kept; an attempt that died unseen adds its own. A refused turn is erased, so it keeps none."""
    from agent.conversation_loop import _join_truncated_parts
    agent._retire_unshown_answer()
    dropped = agent._dropped_answer_text()
    written = _join_truncated_parts([(part, True) for part in (written, dropped) if part and isinstance(part, str)]).strip()
    if (written and written != str(result.get("error") or "").strip()
            and result.get("failure_reason") != FailoverReason.content_policy_blocked.value):
        result["answer_text"] = written
    return result


def limit_reset_epoch(agent: Any, api_error: Exception) -> Optional[float]:
    """Epoch seconds when the provider says its limit lifts (Retry-After header, ``resets_at`` /
    ``retry_after`` body fields, "try again in N" text) — the same datum the backoff honours."""
    from agent.credential_pool import _parse_absolute_timestamp

    try:
        return _parse_absolute_timestamp(agent._extract_api_error_context(api_error).get("reset_at"))
    except Exception:  # advisory only — never break the error path
        return None


# Responses for other failures can still carry rate-limit headers; a reset time only explains a limit.
_LIMIT_REASONS = frozenset({FailoverReason.rate_limit, FailoverReason.upstream_rate_limit, FailoverReason.billing})


def _stamp_limit_reset(result: dict[str, Any], agent: Any, api_error: Exception, classified: Any) -> None:
    """``failure_resets_at`` for structured clients (Desktop card: "Limit resets at HH:mm") and the
    same sentence appended to the chat text every plain surface (CLI/TUI/gateway) renders (#98852)."""
    if classified.reason not in _LIMIT_REASONS:
        return
    context = _classified_context(classified)
    # A refusal of one model knows its own reset; the response names a wait of seconds that does not help.
    resets_at = context.get("reset_at") if context.get("model_credits") else limit_reset_epoch(agent, api_error)
    if resets_at is None:
        return
    result["failure_resets_at"] = resets_at
    if line := limit_reset_copy(resets_at):
        result["final_response"] = f"{result['final_response']}\n\n{line}"


def _oauth_rejection_lines(provider: str, status_code: Optional[int], model: Any) -> tuple[str, ...]:
    """How to sign in again after *provider* rejected its OAuth token."""
    if provider == "openai-codex":
        return (
            "   💡 Codex OAuth token was rejected (HTTP 401). Your token may have been",
            "      refreshed by another client (Codex CLI, VS Code) or another Hermes profile.",
            f"      Sign this profile in again: `{oauth_relogin_command(provider)}`",
        )
    if provider == "xai-oauth":
        return (
            f"   💡 xAI OAuth token was rejected (HTTP {status_code}). To fix:",
            "      re-authenticate with xAI Grok OAuth (SuperGrok / Premium+) from `hermes model`.",
        )
    lines = (
        "   💡 Nous Portal OAuth token was rejected (HTTP 401). Your token may be",
        "      expired, revoked, or your account may be out of credits. To fix:",
        "      1. Re-authenticate: hermes portal",
        "      2. Check your portal account: https://portal.nousresearch.com",
    )
    # ``:free`` is OpenRouter slug syntax; Nous Portal will reject the model
    # name even after a successful re-auth.
    if isinstance(model, str) and model.endswith(":free"):
        lines += (
            f"      ⚠️  Note: `{model}` looks like an OpenRouter slug (`:free` suffix).",
            "         Nous Portal won't recognize that model name. Either switch to a",
            f"         Nous catalog model, or run `/model openrouter:{model}` to use OpenRouter.",
        )
    return lines


def _rejected_key_lines(provider: Any, status_code: Optional[int], base_url: Any, model: Any) -> tuple[str, ...]:
    """What to check when a saved sign-in or an API key was rejected."""
    from hermes_cli.auth_plugin_providers import plugin_profile, plugin_refresh_hook
    if getattr(plugin_profile(str(provider or "")), "auth_type", "") == "external_process":
        return ()  # the CLI owns the login and the reply names its sign-in step: no "API key… hermes setup" hint
    if status_code == 401 and (remedy := discontinued_login_remedy(provider)):
        return f"   💡 {provider_label_for(provider)} rejected your saved sign-in (HTTP 401).", f"      {remedy}"
    if status_code == 401 and plugin_refresh_hook(str(provider or "")) is not None:
        # A plugin OAuth grant the pool could not refresh: the fix is a fresh sign-in, not a key.
        return (f"   💡 {provider} sign-in was rejected (HTTP 401). Sign in again: `{oauth_relogin_command(provider)}`",)
    lines = (
        "   💡 Your API key was rejected by the provider. Check:",
        "      • Is the key valid? Run: hermes setup",
        f"      • Does your account have access to {model}?",
    )
    if base_url_host_matches(str(base_url), "openrouter.ai"):
        lines += ("      • Check credits: https://openrouter.ai/settings/credits",)
    return lines


def _print_nonretryable_auth_guidance(
    agent: Any, classified: Any, *, status_code: Optional[int], provider: Any, base_url: Any, model: Any,
    api_error: Any = None,
) -> None:
    """Actionable guidance for a terminal auth / billing error."""
    if _classified_context(classified).get("usage_window"):
        return  # a plan limit's refusal line and limit panel are its guidance: no second copy, no portal fetch
    from agent.conversation_loop import _print_billing_or_entitlement_guidance, _print_nous_entitlement_guidance

    if classified.reason == FailoverReason.billing and _print_billing_or_entitlement_guidance(
        agent, capability="model access", provider=provider, base_url=str(base_url),
        model=model, unverified=classified.billing_unverified,
    ):
        return
    if provider == "nous" and _print_nous_entitlement_guidance(agent, "Nous model access"):
        return
    if classified.is_auth and typed_endpoint_needs_key(agent):
        return  # the reply says which flag to add
    if provider in {"openai-codex", "xai-oauth", "nous"} and (
        status_code == 401 or _is_xai_bad_credentials_403(provider, status_code, api_error)
    ):
        _vlines(agent, *_oauth_rejection_lines(provider, status_code, model))
    else:
        _vlines(agent, *_rejected_key_lines(provider, status_code, base_url, model))


def _welcome_tier_guidance(classified: Any, *, model: Any, in_chat: bool, door: bool = True) -> str:
    """Copy for a Nous free-tier refusal the classifier parsed (``welcome_refusal`` /
    ``welcome_route`` in ``error_context``); empty for every other error."""
    ctx = _classified_context(classified)
    refusal, route = ctx.get("welcome_refusal"), ctx.get("welcome_route")
    if not refusal and not route:
        return ""
    from hermes_cli.anon_auth import welcome_refusal_copy, welcome_route_refusal_copy
    if refusal:
        return welcome_refusal_copy(refusal, model=str(model or ""), in_chat=in_chat, door=door)
    return welcome_route_refusal_copy(str(route), in_chat=in_chat, door=door)


# Closed tables: every card kind the desktop has copy for. An unknown gateway reason lands on
# "refused" (generic card, sentence kept) rather than a code the desktop cannot key on.
_WELCOME_SURFACE_KINDS = {
    "rate_limited": "rate_limited", "at_capacity": "at_capacity", "admission_closed": "at_capacity",
    "model_not_free": "model_not_free", "feature_not_free": "model_not_free",
}
_WELCOME_ROUTE_KINDS = {
    "tier_disabled": "disabled",
    "session_expired": "outage",  # the renewal failed but the tier is up: a plain Retry mints a new credential
    "named_on_welcome_host": "",  # a named account has already signed in: no sign-in card, copy only
}


def _welcome_surface_kind(classified: Any) -> str:
    """The free-tier failure kind a client renders its card from (``error_surface`` code
    ``free_tier_<kind>``): the welcome refusal's reason, or the route refusal; "" otherwise."""
    ctx = _classified_context(classified)
    refusal, route = ctx.get("welcome_refusal"), ctx.get("welcome_route")
    if isinstance(refusal, dict):
        return _WELCOME_SURFACE_KINDS.get(str(refusal.get("reason") or ""), "refused")
    return _WELCOME_ROUTE_KINDS.get(route, "route") if route else ""


def _stamp_free_tier(result: dict[str, Any], kind: str, message: str) -> dict[str, Any]:
    """Structured free-tier failure block: ``error_surface`` keys its code on ``kind`` and a client
    shows ``message`` (the chat sentence) as the card body instead of its own generic copy."""
    result["free_tier"] = {"kind": kind or "refused", "message": message}
    return result


def _welcome_outage_copy(agent: Any, base_url: Any, classified: Any) -> str:
    """On the Nous free tier, a transport / server failure that outlived every retry reads as one
    plain sentence (the free model is having trouble) rather than the technical summary. Empty
    for every other route and for rate limits / billing, which have their own copy."""
    from hermes_cli.anon_auth import FREE_TIER_OUTAGE_COPY, on_free_model
    # Not ``unknown``: that is the classifier's catch-all for status-less local failures, which
    # are not the free model's trouble.
    if on_free_model(agent, base_url) and classified.reason in (
            FailoverReason.timeout, FailoverReason.overloaded, FailoverReason.server_error):
        return FREE_TIER_OUTAGE_COPY
    return ""


def _missing_vendor_prefix_suggestion(api_error: Exception, provider: Any, model: Any) -> Optional[str]:
    """Prefixed catalogue id when a bare 404 most likely means ``vendor/model`` lost its prefix."""
    if getattr(api_error, "status_code", None) != 404:
        return None
    try:
        from hermes_cli.model_normalize import suggest_prefixed_model_id

        return suggest_prefixed_model_id(str(provider or ""), str(model or ""))
    except Exception:
        return None


def _guardrail_matched_patterns(api_error: Any) -> str:
    """Comma-joined ``metadata.patterns`` from an OpenRouter guardrail 403 body; '' when absent."""
    # Bodies arrive both as raw JSON ("patterns": [...]) and as the SDK's Python repr
    # of it ('patterns': [...]) — match either quote style.
    match = re.search(r"['\"]patterns['\"]\s*:\s*\[([^\]]*)\]", str(api_error))
    return match.group(1).strip() if match else ""


def _dump_failed_request(agent, api_kwargs: Any, reason: str, error: Any) -> None:
    """The request dump of a request that failed for good. Written unless ``HERMES_DUMP_REQUESTS`` is set
    to an off value: the variable left unset keeps this dump, which is often the only record of a 4xx."""
    if api_kwargs is not None and parse_bool(os.getenv("HERMES_DUMP_REQUESTS"), True):
        agent._dump_api_request_debug(api_kwargs, reason=reason, error=error)


# Guidance for the failures whose fix is neither a key nor a retry. ``{provider}`` is the provider's label.
_CLIENT_ERROR_HINTS: dict[FailoverReason, tuple[str, ...]] = {
    **_REASON_EXTRA_LINES,  # #148727: key accepted, pick another provider
    # A WAF/CDN block (#53099, #70566): the key never reached the provider; the usual cause
    # is the SDK User-Agent, which the per-provider extra_headers override.
    FailoverReason.upstream_blocked: (
        "   💡 The endpoint's firewall/CDN blocked the request before it reached the model — your key",
        "      and model access are probably fine. Relays often reject the SDK's default User-Agent:",
        "      set `extra_headers: {User-Agent: HermesAgent/1.0}` on the custom_providers entry,",
        "      or check the proxy/WAF rules and your network.",
    ),
    # The provider refused this prompt, so recovery is a rephrase or another model.
    FailoverReason.content_policy_blocked: (
        f"   💡 {CONTENT_POLICY_NEXT_STEPS}",
        "      To route future blocks to another provider automatically: hermes fallback add",
    ),
    # OpenRouter Guardrails #155460: an account-level content filter judged the payload before any
    # model ran, so the fix is a dashboard setting.
    FailoverReason.guardrail_blocked: (
        "   💡 {provider}'s prompt-injection guardrail rejected the request before it reached any",
        "      model — the key is fine.",
        "      On OpenRouter: Workspaces → Guardrails → set Prompt injection detection to Redact",
        "      or Flag, or allowlist the phrase under Settings → Privacy. Retrying won't help.",
    ),
    # TLS certificate failures are environment problems — name the knobs for each cause.
    FailoverReason.ssl_cert_verification: (
        "   💡 Hermes couldn't verify the provider's security certificate. This fails the same",
        "      way on every retry — fix the environment, then try again:",
        "      • Corporate TLS-inspecting proxy? Ask your administrator to install",
        "        its root certificate in the operating system trust store.",
        "      • Missing/stale system CA store? Refresh the OS certificate store.",
        "        A provider-specific CA can also be configured with ssl_ca_cert.",
        "      • Self-signed local endpoint (llama.cpp, LM Studio, vLLM)? Use http://",
        "        for localhost, or add the server's cert to your trust store.",
    ),
}


@dataclass(frozen=True)
class _FailedRoute:
    """The route a terminal failure happened on, and what its copy needs from it."""

    provider: Any
    base_url: Any
    model: Any

    @property
    def label(self) -> str:
        return provider_label_for(self.provider)

    def is_oauth(self, agent: Any) -> bool:
        return auth_kind(self.provider, agent) == "oauth"


def _report_client_error(
    agent: Any, api_error: Exception, classified: Any, route: _FailedRoute, summary: str, *,
    status_code: Optional[int], welcome_hint: str, prefix_suggestion: Optional[str],
) -> None:
    """The terminal status line and the CLI guidance under it."""
    from gateway.warning_notifications import TerminalFailureText  # the chat filter drops its copy
    from hermes_cli.left_core_migration import host_install_hint

    label = _NONRETRYABLE_LABELS.get(classified.reason, f"{route.label} rejected the request and retrying won't help")
    agent._emit_diagnostic_status(TerminalFailureText(f"❌ {label}: {summary}"))
    # The endpoint/status trace is developer detail: verbose only (the log has it always).
    if getattr(agent, "verbose_logging", False):
        _vlines(
            agent,
            f"   🔌 Provider: {route.provider}  Model: {route.model}  (HTTP {status_code})",
            f"   🌐 Endpoint: {route.base_url}",
        )
    if moved_hint := host_install_hint(route.base_url):  # a host whose plugin left core: install it first
        _vlines(agent, f"   💡 {moved_hint}")
    if welcome_hint:
        # A free-tier gate or a wrong-host refusal: the way forward is a sign-in or another
        # provider, never the key/credits advice below.
        _vlines(agent, f"   💡 {welcome_hint}")
    elif classified.is_auth or classified.reason == FailoverReason.billing:
        _print_nonretryable_auth_guidance(
            agent, classified, status_code=status_code, provider=route.provider, base_url=route.base_url,
            model=route.model, api_error=api_error,
        )
    elif classified.reason == FailoverReason.model_not_found:
        _vlines(agent, f"   💡 Model '{route.model}' isn't available on {route.label}. Pick another with /model.")
        if prefix_suggestion:
            _vlines(agent, f"      Did you mean '{prefix_suggestion}'? It looks like the vendor prefix is missing.")
    elif classified.reason not in _NONRETRYABLE_LABELS:
        _vlines(agent, f"   💡 Fix: pick another model (/model), or check `{display_hermes_home()}/logs/agent.log`.")
    _vlines(agent, *(line.replace("{provider}", route.label) for line in _CLIENT_ERROR_HINTS.get(classified.reason, ())))


def nonretryable_client_error_result(
    agent: Any, api_error: Exception, classified: Any, *, status_code: Optional[int],
    api_kwargs: Any, api_messages: Any, messages: list[dict[str, Any]], conversation_history: Any,
    api_call_count: int, approx_tokens: int, provider: Any, base_url: Any, model: Any,
    delivered: str = "", current_turn_user_idx: Any = None,
) -> dict[str, Any]:
    """Terminal path for a non-retryable 4xx once fallback is exhausted: debug dump, flush
    the retry trace, print auth / billing / content-policy / TLS guidance, persist (skipped
    for likely context-overflow 400s so the failure does not grow the session), build result."""
    # Result/guidance helpers stay in the loop module (tests import + patch them there).
    from agent.conversation_loop import _billing_failure_result, _usage_window_refusal
    from agent.turn_usage import flush_pending_moa_usage

    _dump_failed_request(agent, api_kwargs, "non_retryable_client_error", api_error)
    # Terminal — flush buffered context so the user sees what was tried before the abort.
    agent._flush_status_buffer()
    # Summarize once: Cloudflare/proxy HTML pages and raw provider bodies must be
    # collapsed here or they leak verbatim via the ``error`` field.
    summary = agent._summarize_api_error(api_error)
    if classified.reason == FailoverReason.guardrail_blocked and (patterns := _guardrail_matched_patterns(api_error)):
        # The summary keeps only error.message; the pattern names are what the user allowlists.
        summary = f"{summary} (matched patterns: {patterns})"
    route = _FailedRoute(provider, base_url, model)
    welcome_hint = _welcome_tier_guidance(classified, model=model, in_chat=False)
    prefix_suggestion = _missing_vendor_prefix_suggestion(api_error, provider, model)
    _report_client_error(
        agent, api_error, classified, route, summary, status_code=status_code, welcome_hint=welcome_hint,
        prefix_suggestion=prefix_suggestion,
    )
    logger.error("%sNon-retryable client error: %s", agent.log_prefix, api_error)
    flush_pending_moa_usage(agent)
    if classified.reason == FailoverReason.content_policy_blocked:
        return _refused_turn_result(
            agent, messages, conversation_history, api_call_count, current_turn_user_idx, route.label, summary)
    # Persisting the failed message of a likely context overflow (400 + large session) grows the session and
    # repeats the failure on the next attempt (#1630).
    if status_code == 400 and (approx_tokens > 50000 or len(api_messages) > 80):
        _vlines(agent, "⚠️  Skipping session persistence for large failed session to prevent growth loop.")
    else:
        agent._persist_session(messages, conversation_history)
    # Billing walls get the same structured recovery descriptor as the max-retries path
    # so every surface renders one consistent signal.
    if classified.reason == FailoverReason.billing:
        return _billing_failure_result(
            classified=classified, summary=summary, messages=messages,
            api_call_count=api_call_count, provider=provider, base_url=base_url, model=model,
            usage_window=_usage_window_refusal(agent, classified, api_messages), oauth=route.is_oauth(agent),
        )
    # Every surface reads final_response; the CLI hint lines never reach chat. A free-tier refusal is fully
    # explained by its own sentence; the raw provider summary is for the log, not a first-time user's chat.
    reply = _welcome_tier_guidance(classified, model=model, in_chat=True) if welcome_hint else nonretryable_copy(
        classified, provider=provider, model=model, summary=summary, prefix_suggestion=prefix_suggestion, agent=agent,
    )
    # The verdict fields: without them the UI descriptor (agent/error_surface.py) reads a rejected OAuth token
    # as a retryable "Provider error" and offers Retry instead of a re-login. The live credential's kind makes
    # an auth card offer a sign-in, not a key field (#158828).
    result = _failed_turn_result(reply, messages, api_call_count, summary)
    result.update(_verdict_fields(classified), auth_kind=auth_kind(str(provider or ""), agent))
    _keep_delivered_partial(result, summary, delivered)
    _stamp_limit_reset(result, agent, api_error, classified)
    if welcome_hint and (kind := _welcome_surface_kind(classified)):
        # The card form: the desktop renders the sign-in as a button, so no "To sign in" tail.
        _stamp_free_tier(result, kind, _welcome_tier_guidance(classified, model=model, in_chat=True, door=False))
    return result


def _refused_turn_result(
    agent: Any, messages: list[dict[str, Any]], conversation_history: Any, api_call_count: int,
    current_turn_user_idx: Any, provider_label: str, summary: str,
) -> dict[str, Any]:
    """A safety refusal that arrived as an exception (400 / APIError), treated like the HTTP-200 refusal: do NOT
    persist the refused turn, and hand back the PRE-refusal history so an in-memory surface (CLI/TUI/ACP keep
    result["messages"] as live history) carries nothing forward. A refusal is deterministic for the unchanged
    conversation, so a persisted refused turn re-trips the filter on every later message and locks the chat; the
    owner erases the durable turn-start row after the lease releases. Mirrors #1630."""
    from agent.conversation_loop import _content_policy_blocked_result
    from agent.turn_context import history_before_current_turn, refused_turn_boundary_row_id

    return _content_policy_blocked_result(
        history_before_current_turn(messages, current_turn_user_idx, conversation_history, agent=agent), api_call_count,
        final_response="⚠️ " + content_policy_copy(label=provider_label, summary=summary),
        error_detail=summary,
        boundary_row_id=refused_turn_boundary_row_id(messages, current_turn_user_idx, agent=agent),
    )


_STREAM_DROP_MARKERS = (
    "connection lost", "connection reset", "connection closed", "network connection",
    "network error", "terminated",
)


def _report_exhaustion(
    agent: Any, api_error: Exception, classified: Any, route: _FailedRoute, summary: str, *, attempts: int,
    is_rate_limited: bool,
) -> str:
    """The terminal status line once every retry failed; returns the billing guidance it printed, if any."""
    # Result/guidance helpers stay in the loop module (tests import + patch them there).
    from agent.conversation_loop import _billing_or_entitlement_message, _print_billing_or_entitlement_guidance
    from gateway.warning_notifications import TerminalFailureText  # the chat filter drops its copy

    if classified.reason != FailoverReason.billing:
        if is_rate_limited:
            reset = reset_hint(api_error)
            status = (f"❌ Rate limited after {attempts} {'attempt' if attempts == 1 else 'retries'} — {summary}"
                      f"{f' (resets in {reset})' if reset else ''}")
        else:
            status = f"❌ API failed after {attempts} retries — {summary}"
        agent._emit_diagnostic_status(TerminalFailureText(status))
        return ""
    agent._emit_diagnostic_status(TerminalFailureText(
        # Ambiguous body — hedge the terminal line.
        f"❌ Provider reported usage/credit exhaustion (unverified — may be a content-filter rejection) — {summary}"
        if classified.billing_unverified else f"❌ Billing or credits exhausted — {summary}"
    ))
    # A plan limit (usage-window 402) carries its own refusal line: no portal fetch, no second copy.
    if (classified.error_context or {}).get("usage_window"):
        return ""
    wall: dict[str, Any] = {
        "capability": "model access", "provider": route.provider, "base_url": str(route.base_url), "model": route.model,
        "unverified": classified.billing_unverified,
    }
    guidance = _billing_or_entitlement_message(**wall, oauth=route.is_oauth(agent))
    _print_billing_or_entitlement_guidance(agent, **wall)
    return guidance


def _exhausted_reply(
    agent: Any, api_error: Exception, classified: Any, route: _FailedRoute, summary: str, attempts: int,
    welcome_hint: str,
) -> tuple[str, str]:
    """``(chat text, free-tier failure kind)`` of a non-billing failure. Every surface reads the chat text (the 💡
    lines are CLI-only), so it carries the plain what-happened + next step itself."""
    if welcome_hint:
        return _welcome_tier_guidance(classified, model=route.model, in_chat=True), _welcome_surface_kind(classified)
    if outage := _welcome_outage_copy(agent, route.base_url, classified):
        return outage, "outage"
    reset_at = classified.error_context.get("reset_at")
    return exhausted_copy(
        classified.reason.value, label=route.label, attempts=attempts, error=api_error,
        summary=summary, reset_seconds=reset_at - time.time() if reset_at else None,
    ), ""


def _drop_advice(
    agent: Any, api_error: Exception, classified: Any, error_msg: str, provider: Any, model: Any,
) -> str:
    """Print the guidance for a dropped stream and return its chat form ("" when neither applies)."""
    advice = ""
    # SSE stream-drop (e.g. "Network connection lost"): usually a proxy/CDN cutting a very
    # large tool call mid-response.
    # health: allow HX014 -- picks the advice printed for an already classified failure, never the recovery
    stream_drop = not getattr(api_error, "status_code", None) and any(p in error_msg for p in _STREAM_DROP_MARKERS)
    if stream_drop:
        _vlines(
            agent,
            "   💡 The provider's stream connection keeps dropping. This often happens "
            "when the model tries to write a very large file in a single tool call.",
            "      Try asking the model to use execute_code with Python's open() for "
            "large files, or to write the file in smaller sections.",
        )
        advice = (
            "\n\nThe connection kept dropping while the model was writing — this often "
            "happens when it writes a very large file in one go. Ask me to write the file in "
            "smaller sections (or via execute_code with Python's open())."
        )
    # A known reasoning model hit a transport error before the first content token. Its guidance wins: the
    # stream-drop one would wrongly suggest splitting large file writes.
    if is_thinking_timeout(classified, model, error_msg):
        guidance = build_thinking_timeout_guidance(provider=provider, model=model)
        _vlines(agent, f"   💡 {guidance.strip()}")
        advice = "\n\n" + guidance
    return advice


def max_retries_exhausted_result(
    agent: Any, api_error: Exception, classified: Any, *, attempts: int, is_rate_limited: bool,
    error_msg: str, api_kwargs: Any, api_messages: Any, messages: list[dict[str, Any]],
    conversation_history: Any, api_call_count: int, approx_tokens: int, provider: Any,
    base_url: Any, model: Any, delivered: str = "",
) -> dict[str, Any]:
    """Terminal path once retries, transport recovery and fallback all failed: flush the
    trace, emit the billing / rate-limit / generic status, print stream-drop or thinking-timeout
    guidance (the latter wins), persist, build the result with ``failure_reason`` /
    ``failure_retryable`` / ``billing_block``."""
    from agent.conversation_loop import _billing_block_dict, _billing_terminal_label
    from agent.turn_usage import flush_pending_moa_usage

    agent._flush_status_buffer()
    summary = agent._summarize_api_error(api_error)
    route = _FailedRoute(provider, base_url, model)
    billing_guidance = _report_exhaustion(
        agent, api_error, classified, route, summary, attempts=attempts, is_rate_limited=is_rate_limited)
    _vlines(agent, f"   💀 Final error: {summary}")
    welcome_hint = _welcome_tier_guidance(classified, model=model, in_chat=False)
    if welcome_hint:
        _vlines(agent, f"   💡 {welcome_hint}")
    advice = _drop_advice(agent, api_error, classified, error_msg, provider, model)
    logger.error(
        "%sAPI call failed after %s retries. %s | provider=%s model=%s msgs=%s tokens=~%s",
        agent.log_prefix, attempts, summary, provider, model, len(api_messages), f"{approx_tokens:,}",
    )
    _dump_failed_request(agent, api_kwargs, "max_retries_exhausted", api_error)
    flush_pending_moa_usage(agent)
    agent._persist_session(messages, conversation_history)
    billing_block, billing_unverified, free_tier_kind = None, False, ""
    if classified.reason == FailoverReason.billing:
        billing_unverified = classified.billing_unverified
        reply = _billing_terminal_label(summary, billing_unverified) + (f"\n\n{billing_guidance}" if billing_guidance else "")
        # Structured recovery descriptor so every surface renders the same link + label.
        billing_block = _billing_block_dict(provider, base_url, model, billing_guidance, unverified=billing_unverified)
    else:
        reply, free_tier_kind = _exhausted_reply(agent, api_error, classified, route, summary, attempts, welcome_hint)
    result = _failed_turn_result(reply + advice, messages, api_call_count, summary)
    result.update(
        _verdict_fields(classified),
        # True when the billing verdict rests on an ambiguous body.
        billing_unverified=billing_unverified,
        # Present only for billing walls: (provider, billing_url, is_nous, message).
        billing_block=billing_block,
    )
    _keep_delivered_partial(result, summary, delivered)
    message = _welcome_tier_guidance(
        classified, model=model, in_chat=True, door=False) if welcome_hint else result["final_response"]
    # A used-up free allowance is several limits at once: the soonest reset is no promise.
    if free_tier_kind != "rate_limited":
        _stamp_limit_reset(result, agent, api_error, classified)
    if free_tier_kind:
        _stamp_free_tier(result, free_tier_kind, message)
    return result


def log_api_error_attempt(
    agent: Any, api_error: Exception, *, retry_count: int, max_retries: int,
    status_code: Optional[int], elapsed_time: float, api_messages: Any, approx_tokens: int,
    retryable: bool = True,
) -> tuple[str, str, Any, Any, Any]:
    """Log one failed API attempt (warning + buffered retry trace, OpenRouter "no tool
    endpoints" hint, bare-404 missing-vendor-prefix hint); the buffer only surfaces if every
    retry+fallback exhausts. Returns ``(error_type, error_msg, provider, base_url, model)``.

    ``retryable=False`` (the classifier's verdict, e.g. a 401 on a static-key route) is
    named on the line: a bare ``attempt 1/3`` promises a second attempt that never comes
    and sends readers hunting for a retry bug (#73237)."""
    error_type, error_msg = type(api_error).__name__, str(api_error).lower()
    _error_summary = agent._summarize_api_error(api_error)
    _attempt = f"attempt {retry_count}/{max_retries}" + ("" if retryable else ", not retryable")
    logger.warning(
        "API call failed (%s) error_type=%s %s summary=%s",
        _attempt, error_type, agent._client_log_context(), _error_summary,
    )

    _provider, _base, _model = agent.provider, agent.base_url, agent.model
    _blines(agent, f"⚠️  {_attempt[0].upper()}{_attempt[1:]} failed: {_error_summary}")
    # Exception class, endpoint, raw body and token counts are developer detail: verbose only.
    if getattr(agent, "verbose_logging", False):
        _status_code_str = f" [HTTP {status_code}]" if status_code else ""
        _blines(
            agent,
            f"   🔌 {error_type}{_status_code_str}  Provider: {_provider}  Model: {_model}",
            f"   🌐 Endpoint: {_base}",
        )
        if status_code and status_code < 500 and (body := getattr(api_error, "body", None)):
            _blines(agent, f"   📋 Details: {str(body)[:300]}")
        _blines(agent, f"   ⏱️  Elapsed: {elapsed_time:.2f}s  Context: {len(api_messages)} msgs, ~{approx_tokens:,} tokens")

    if agent._is_openrouter_url() and "support tool use" in error_msg:
        _blines(agent, f"   💡 No OpenRouter providers for {_model} support tool calling with your current settings.")
        from agent.chat_completion_helpers import _provider_preferences_for_agent
        if _provider_preferences_for_agent(agent).get("only"):
            _blines(
                agent,
                "      Your provider_routing.only restriction is filtering out tool-capable providers.",
                "      Try removing the restriction or adding providers that support tools for this model.",
            )
        _blines(agent, f"      Check which providers support tools: https://openrouter.ai/models/{_model}")

    # Bare 404 on a ``vendor/model`` catalogue usually means the id lost its prefix; the
    # provider never names the model, so we do.
    _suggestion = _missing_vendor_prefix_suggestion(api_error, _provider, _model)
    if _suggestion:
        _blines(
            agent,
            f"   💡 Model '{_model}' is not a valid id for provider {_provider} — it is missing its vendor prefix.",
            f"      Did you mean '{_suggestion}'?  Re-pick it with /model.",
        )
    return error_type, error_msg, _provider, _base, _model


_ZAI_POLICY_NOTES = {
    "zai_coding_overload_long": " (Z.AI Coding overload adaptive long backoff)",
    "zai_coding_overload_short": " (Z.AI Coding overload short retry)",
}


def reset_hint(api_error: Exception) -> str:
    """``"~13m"`` until the ``reset_at`` parsed from *api_error* (epoch s/ms or ISO-8601), else ``""``.

    A bare "Rate limited. Waiting 60s" hides the one fact that decides whether to wait or switch
    models (#26889): a per-minute throttle and a 13-minute plan window look identical without it."""
    from agent.agent_runtime_helpers import extract_api_error_context
    from agent.credential_pool import _parse_absolute_timestamp
    from hermes_cli.duration_format import format_duration_compact
    reset_at = extract_api_error_context(api_error).get("reset_at")
    if reset_at is None:
        return ""
    remaining = (_parse_absolute_timestamp(reset_at) or 0.0) - time.time()
    return f"~{format_duration_compact(remaining)}" if remaining >= 1 else ""


def compute_error_backoff(
    agent: Any, api_error: Exception, *, retry_count: int, max_retries: int, is_rate_limited: bool,
    is_zai_coding_overload: bool, base_url: Any, model: Any, primary_wait: Optional[float] = None,
) -> float:
    """Pick the wait before the next API retry and announce it. ``primary_wait``
    (``claim_primary_retry``) already covers the provider's reset. Otherwise Retry-After wins for
    rate limits and any other retryable error (capped at ``RETRY_AFTER_CAP_S``), except a
    CDN-generated error page met by an attended turn: its first one per turn retries in under a
    second; otherwise jittered backoff, replaced by the adaptive policy for 429s / Z.AI overloads. Retries are
    buffered (replayed only if every retry fails); a long Z.AI Coding wait, a credit hold or a non-rate-limit
    ``Retry-After`` over ``LIVE_RETRY_WAIT_CAP_S`` is announced when it starts."""
    # Imported lazily so tests that patch ``agent.retry_utils.jittered_backoff`` /
    # ``adaptive_rate_limit_backoff`` (incl. the run_agent conftest fast-backoff fixture) intercept.
    from agent.retry_utils import (
        LIVE_RETRY_WAIT_CAP_S, RETRY_AFTER_CAP_S, adaptive_rate_limit_backoff, jittered_backoff,
        edge_error_page, in_flight_credit_hold,
    )
    from agent.session_source import is_attended
    from hermes_cli.anon_auth import on_free_model

    # Respect Retry-After on every retryable provider error, not just 429s. Retryable
    # 5xx responses (e.g. Cloudflare 520/524) also carry the header or a structured
    # ``retry_after`` problem-detail body field; ignoring either turns an origin
    # outage into a retry storm.
    _retry_after = primary_wait or provider_retry_after_seconds(api_error)
    if _retry_after is None:
        wait_time = jittered_backoff(retry_count, base_delay=2.0, max_delay=60.0)
    else:
        wait_time = _retry_after = min(_retry_after, RETRY_AFTER_CAP_S)
    _backoff_policy = None
    _adaptive = is_rate_limited or is_zai_coding_overload
    if (not _adaptive and agent._edge_page_fast_retry_used is not True
            and is_attended(agent) and edge_error_page(api_error)):
        # Cloudflare's 5xx page always says ``retry_after: 60``; a person watching the turn gets one
        # quick retry per turn, and any later failure waits out the cooldown as before.
        agent._edge_page_fast_retry_used = True
        _retry_after, wait_time = None, jittered_backoff(1, base_delay=0.5, max_delay=0.5)
    if _adaptive and _retry_after is None:
        wait_time, _backoff_policy = adaptive_rate_limit_backoff(
            retry_count, base_url=str(base_url), model=model, error=api_error, default_wait=wait_time,
        )
    _reset = reset_hint(api_error) if _adaptive else ""
    _free_busy = is_rate_limited and on_free_model(agent, base_url)
    _credit_hold = bool(in_flight_credit_hold(api_error))
    _wait_reason = ("The free model is busy" if _free_busy
                    else "OpenRouter is holding your credit for requests still in progress" if _credit_hold
                    else "Provider overloaded" if is_zai_coding_overload and not is_rate_limited else "Rate limited")
    if _adaptive:
        _policy_note = _ZAI_POLICY_NOTES.get(_backoff_policy or "", "")
        _status = (f"⏱️ {_wait_reason}.{f' Resets in {_reset}.' if _reset else ''} Waiting {wait_time:.1f}s "
                   f"(attempt {retry_count + 1}/{max_retries}){_policy_note}...")
        _announce_now = _backoff_policy == "zai_coding_overload_long" or _credit_hold
    else:
        _status = f"⏳ Retrying in {wait_time:.1f}s (attempt {retry_count}/{max_retries})..."
        # A 5xx Retry-After can reach the cap; buffering it would leave the user silent for minutes.
        _announce_now = _retry_after is not None and _retry_after > LIVE_RETRY_WAIT_CAP_S
    (agent._emit_diagnostic_status if _announce_now else agent._buffer_diagnostic_status)(_status)
    # The buffered line replays only if every retry fails; the live status line is transient
    # (rewritten by the next frame, cleared on recovery), so it names the wait on every retry
    # without adding transcript chatter. The reset window belongs here too: during the wait this
    # line is where the user learns whether to sit it out or switch models.
    if _reset:
        _live_reason = f"{_wait_reason if _credit_hold else _wait_reason.lower()} — resets in {_reset},"
    else:
        _live_reason = "the free model is busy —" if _free_busy else "waiting on provider —"
    agent._emit_diagnostic_wait(
        f"⏳ {_live_reason} retrying in {wait_time:.0f}s (attempt {retry_count}/{max_retries})"
    )
    logger.warning(
        "Retrying API call in %ss (attempt %s/%s) %s policy=%s error=%s",
        wait_time, retry_count, max_retries, agent._client_log_context(),
        _backoff_policy or "default", api_error,
    )
    return wait_time


def free_tier_cooldown_ends_turn(agent: Any, api_error: Exception, base_url: Any) -> bool:
    """True when an attended session on the free model meets a cooldown longer than a person
    sits through. The free tier's pause is service-wide: a 600 s retry met a second 429 while its
    1069 s window ran, so the caller ends the attempt cycle now (fallback, or the reset time and
    the sign-in / model doors). Every other provider, and every unattended run (cron, messaging,
    ``hermes chat -q``), waits out its ``Retry-After``: a paid bucket reopens on time, and
    ``fallback.min_switch_reset_seconds`` relies on that wait."""
    from agent.retry_utils import LIVE_RETRY_WAIT_CAP_S
    from agent.session_source import is_attended
    from hermes_cli.anon_auth import on_free_model
    if not (on_free_model(agent, base_url) and is_attended(agent)):
        return False
    cooldown = provider_retry_after_seconds(api_error)
    return cooldown is not None and cooldown > LIVE_RETRY_WAIT_CAP_S


def validate_response_shape(agent: Any, response: Any) -> tuple[bool, list[str]]:
    """Validate the raw provider response via the transport; ``(response_invalid,
    error_details)``. A Codex ``failed``/``cancelled`` status (e.g. quota exhaustion) is
    invalid so the fallback chain triggers; an empty Codex ``output`` with non-empty
    ``output_text`` is deferred to normalization."""
    if agent._get_transport().validate_response(response):
        return False, []
    if response is None:
        return True, ["response is None"]
    detail = _invalid_codex_detail(agent, response) if agent.api_mode == "codex_responses" else _invalid_shape_detail(agent, response)
    return detail is not None, [] if detail is None else [detail]


def _invalid_codex_detail(agent: Any, response: Any) -> Optional[str]:
    """Why a Responses reply without output is invalid; None when normalization can still recover its text."""
    status = str(getattr(response, "status", "") or "").strip().lower()
    if status in {"failed", "cancelled"}:
        message = _codex_soft_failure_error(response).get("message") or f"Responses API returned status '{status}'"
        logger.warning(
            "Codex response status='%s' (error=%s). Routing to fallback. %s", status, message, agent._client_log_context(),
        )
        return f"response.status={status}: {message}"
    # Stream backfill may have failed but normalize can still recover from output_text.
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        logger.debug(
            "Codex response.output is empty but output_text is present (%d chars); deferring to normalization.",
            len(text.strip()),
        )
        return None
    logger.warning(
        "Codex response.output is empty after stream backfill (status=%s, incomplete_details=%s, model=%s). %s",
        getattr(response, "status", None), getattr(response, "incomplete_details", None),
        getattr(response, "model", None), f"api_mode={agent.api_mode} provider={agent.provider}",
    )
    return "response.output is empty"


def _invalid_shape_detail(agent: Any, response: Any) -> str:
    if agent.api_mode == "anthropic_messages":
        return "response.content invalid (not a non-empty list)"
    if agent.api_mode == "bedrock_converse":
        return "Bedrock response invalid (no output or choices)"
    if not hasattr(response, 'choices'):
        return "response has no 'choices' attribute"
    if response.choices is None:
        return "response.choices is None"
    if response.choices and (failed := failed_finish_reason(response)):
        return f"provider ended the reply with finish_reason={failed}"
    return "response.choices is empty"


def _error_code(error: Any) -> Optional[int]:
    code = getattr(error, 'code', None)
    if code is None and isinstance(error, dict):
        code = error.get('code')
    try:
        return None if code is None else int(code)
    except (TypeError, ValueError):
        return None


def describe_invalid_response(agent: Any, response: Any, api_duration: float) -> tuple[str, str, str]:
    """Diagnostics for an empty/malformed response: ``(error_msg, provider_name,
    failure_hint)``. The hint is derived from the provider error code (524/504/429/
    5xx) and the response time, instead of always assuming rate limiting."""
    error_msg = provider_name = "Unknown"
    error = response.error if response and hasattr(response, 'error') else None
    if error:
        # A typed ``ResponseError`` stringifies as its repr; show the provider's message.
        error_msg = _codex_soft_failure_error(response).get("message") or str(error)
        if hasattr(error, 'metadata') and error.metadata:
            provider_name = error.metadata.get('provider_name', 'Unknown')
    elif response and hasattr(response, 'message') and response.message:
        error_msg = str(response.message)

    # OpenRouter often returns the actual model used.
    if provider_name == "Unknown" and response and hasattr(response, 'model') and response.model:
        provider_name = f"model={response.model}"
    if provider_name == "Unknown" and response and agent.verbose_logging:
        attrs = {k: str(v)[:100] for k, v in vars(response).items() if not k.startswith('_')}
        logging.debug(f"Response attributes for invalid response: {attrs}")
    return error_msg, provider_name, _failure_hint_for(_error_code(error) if error else None, api_duration)


_CODE_HINTS = {
    524: "upstream provider timed out (Cloudflare 524, {secs:.0f}s)",
    504: "upstream gateway timeout (504, {secs:.0f}s)",
    429: "rate limited by upstream provider (429)",
    **dict.fromkeys((500, 502), "upstream server error ({code}, {secs:.0f}s)"),
    **dict.fromkeys((503, 529), "upstream provider overloaded ({code})"),
}


def _failure_hint_for(code: Optional[int], api_duration: float) -> str:
    """Human-readable hint from the provider error code and response time."""
    if code is not None:
        reason = _CODE_HINTS.get(code, "upstream error (code {code}, {secs:.0f}s)")
        return reason.format(code=code, secs=api_duration)
    if api_duration < 10:
        return f"fast response ({api_duration:.1f}s) — likely rate limited"
    if api_duration > 60:
        return f"slow response ({api_duration:.0f}s) — likely upstream timeout"
    return f"response time {api_duration:.1f}s"


_RouteAction = Literal["return", "break", "continue", "fallthrough"]


@dataclass
class ClassifiedErrorVerdict:
    """Outcome of ``route_classified_error``. ``action``: ``"return"`` (terminal result),
    ``"break"`` (restart armed on ``_retry``), ``"continue"`` (re-enter the retry loop; Nous
    guard re-check) or ``"fallthrough"`` (proceed to overflow / client-error / backoff
    handling). The remaining fields are loop locals the router rebound or computed."""

    action: _RouteAction
    result: Optional[dict[str, Any]]
    status_code: Optional[int]
    messages: list[dict[str, Any]]
    active_system_prompt: Any
    conversation_history: Any
    retry_count: int
    max_retries: int
    compression_attempts: int
    provider_overflow_recovery_pending: bool
    is_rate_limited: bool
    wrapped_output_cap_budget: Optional[int]
    is_zai_coding_overload: bool
    primary_wait: Optional[float] = None  # claimed from fallback.rate_limit_retries: wait, then ask the primary again

    def end(self, action: _RouteAction, result: Optional[dict[str, Any]] = None) -> bool:
        self.action, self.result = action, result
        return True


_RATE_LIMIT_REASONS = frozenset({
    FailoverReason.rate_limit, FailoverReason.billing, FailoverReason.upstream_rate_limit,
})
_TRANSPORT_FAILURE_REASONS = frozenset({FailoverReason.timeout, FailoverReason.overloaded})


def _eager_fallback_status(classified: Any, is_upstream: bool, is_transport_failure: bool) -> str:
    """Status line announcing an eager fallback switch."""
    if is_upstream:
        name = (classified.error_context or {}).get("upstream_provider", "aggregator")
        return f"⚠️ Upstream {name} rate-limited — switching to fallback model..."
    if classified.reason == FailoverReason.billing:
        what = ("Provider reported usage/credit exhaustion (unverified — may be a content-filter rejection)"
                if classified.billing_unverified else "Billing or credits exhausted")
    else:
        what = "Provider unreachable" if is_transport_failure else "Rate limited"
    return f"⚠️ {what} — switching to fallback provider..."


def activate_codex_app_server_fallback(agent: Any, result: dict[str, Any]) -> bool:
    """The codex app-server runtime reports a failed turn as ``result["error"]`` text instead of
    raising, so the generic classify -> ``fallback_providers`` chain never saw it (#71633).
    Classify that text; on a billing / rate-limit verdict activate the configured fallback and
    return True so the caller re-runs the same user turn on the generic loop."""
    error = result.get("error")
    if not error or result.get("interrupted") or not agent._has_pending_fallback():
        return False
    classified = classify_api_error(
        RuntimeError(str(error)), provider=agent.provider or "", model=agent.model or "",
    )
    if classified.reason not in _RATE_LIMIT_REASONS:
        return False
    agent._buffer_diagnostic_status(
        _eager_fallback_status(classified, classified.reason == FailoverReason.upstream_rate_limit, False))
    from agent.fallback_notice import record_fallback_trigger
    record_fallback_trigger(agent, classified.reason, str(error))
    if activate_fallback_transition(agent, FallbackResume.RERUN_TURN, reason=classified.reason) is None:
        return False
    # The status above is dropped once the fallback answers: log the trigger (#152101).
    logger.warning("%sCodex app-server turn failed (%s: %s) — switched to fallback",
                   agent.log_prefix, classified.reason.value, str(error)[:200])
    return True


def _is_genuine_nous_rate_limit(agent: Any, api_error: Exception, error_context: Any, classified: Any = None) -> bool:
    """Record a genuine account-level Nous 429 to the cross-session breaker; upstream
    capacity 429s (no exhausted bucket in headers or last-known state) are left alone.

    *error_context* is the turn's (``extract_api_error_context``); *classified* brings the
    classifier's own context, where a welcome-tier ``rate_limited`` refusal and its ``reset_at``
    live. A long welcome reset is an exhausted allowance whatever the headers say, and the one
    place the user is told that signing in lifts it."""
    _genuine = False
    try:
        from agent.nous_rate_guard import (
            is_genuine_nous_rate_limit, is_long_welcome_rate_limit, on_chatgpt_plan, record_turn_rate_limit)
        if on_chatgpt_plan(agent.api_key, agent.model):
            return False  # OpenAI's limit; last-known state may be another model's
        headers = getattr(getattr(api_error, "response", None), "headers", None)
        from hermes_cli.anon_auth import is_anonymous_agent
        anonymous = is_anonymous_agent(agent)
        context = _classified_context(classified)
        # Only an anonymous request's fairshare body is an allowance verdict; named
        # requests keep the exhausted-bucket rule, whatever their host or body says.
        _genuine = (
            (anonymous and is_long_welcome_rate_limit(context))
            or is_genuine_nous_rate_limit(headers=headers, last_known_state=agent._rate_limit_state))
        if _genuine:
            merged = {**(error_context if isinstance(error_context, dict) else {}), **context}
            record_turn_rate_limit(agent, headers, merged, classified, anonymous)
        else:
            logger.info("Nous 429 looks like upstream capacity (no exhausted bucket in headers or last-known state) "
                        "-- not tripping cross-session breaker.")
    except Exception:
        pass
    return _genuine


def _recover_long_context_tier(
    agent: Any, classified: Any, _retry: TurnRetryState, v: ClassifiedErrorVerdict, *, error_msg: str,
    api_messages: Any, system_message: Any, max_compression_attempts: int, api_call_count: int, effective_task_id: Any,
) -> bool:
    """Anthropic 429 "Extra usage is required for long context requests" is a subscription-tier limit, not
    transient: cap at 200k and compress. Already capped and resent through a summary cooldown: defer. True when
    ``v`` says what happens next; False (compression exhausted or no help) is normal error handling."""
    from agent.compaction.transcript_anchors import conversation_history_after_compression
    from agent.compaction.turn.preflight_flow import cooldown_resend_deferral, overflow_noop_deferral_reason
    from agent.conversation_loop import _compression_deferred_result
    from agent.model_metadata import estimate_request_tokens_rough

    # Overhead-aware request size so recovery arms on the true request
    # (msgs + tools + system), not the tool-blind message count.
    tokens = estimate_request_tokens_rough(api_messages, tools=request_tools(agent, agent.tools) or None)
    old_ctx, admission = _cap_long_context_tier(agent, error_msg, tokens)
    if deferred := cooldown_resend_deferral(agent, v.messages, v.conversation_history, api_call_count):
        return v.end("return", deferred)
    # A reduced window or a shrunk transcript is progress worth a resend.
    progress = old_ctx > _LONG_CONTEXT_TIER_CAP
    if not admission.allow:
        # A latch the session says lapses (or is still under its deferral cap) defers the turn. A fatal one
        # spends no pass: the reduced window alone may still be worth a resend.
        reason = overflow_noop_deferral_reason(agent, tokens, admission.reason)
        if reason is not None:
            agent._persist_session(v.messages, v.conversation_history)
            return v.end("return", _compression_deferred_result(agent, v.messages, api_call_count, reason=reason))
    else:
        v.compression_attempts += 1
        if v.compression_attempts > max_compression_attempts:
            return False
        rows = len(v.messages)
        v.messages, v.active_system_prompt = agent._compress_context(
            v.messages, system_message, approx_tokens=tokens, task_id=effective_task_id, bypass_cooldown=True,
            trigger="overflow", overflow_reason=classified.reason.value,
        )
        v.conversation_history = conversation_history_after_compression(agent, v.messages, v.conversation_history)
        if is_interrupt_requested(agent):
            stopped = end_turn_on_compression_interrupt(
                agent, _retry, messages=v.messages, conversation_history=v.conversation_history,
                api_call_count=api_call_count,
            )
            return v.end("break" if stopped is None else "return", stopped)
        progress = progress or len(v.messages) < rows
    if not progress:
        return False
    agent._buffer_diagnostic_status(
        COMPRESSION_RETRY_CONTEXT_REDUCED_STATUS_TEMPLATE.format(new_ctx=_LONG_CONTEXT_TIER_CAP, old_ctx=old_ctx))
    stopped = restart_after_compression(
        agent, _retry, messages=v.messages, conversation_history=v.conversation_history, api_call_count=api_call_count)
    if stopped is not None:
        return v.end("return", stopped)
    # Provider proved the request doesn't fit the reduced window; row count
    # isn't proof the rebuilt one does. Recheck before the next call.
    v.provider_overflow_recovery_pending = True
    return v.end("break")


def _wants_eager_fallback(agent: Any, classified: Any, v: ClassifiedErrorVerdict) -> bool:
    """Rate-limit/billing switches now (the primary won't recover in time); a transport failure gets one retry
    first. Not while credential-pool rotation may recover (#11314), except an upstream-aggregator 429, which the
    pool can't help."""
    context = _classified_context(classified)
    due = (v.is_rate_limited and v.wrapped_output_cap_budget is None) or (
        classified.reason in _TRANSPORT_FAILURE_REASONS and v.retry_count >= 2)
    if (
        not due
        or context.get("hook_declines_fallback")
        or (context.get("usage_window") and not _fallback_on_usage_window())
        or agent._fallback_index >= len(agent._fallback_chain)
    ):
        return False
    return classified.reason == FailoverReason.upstream_rate_limit or not _pool_may_recover_from_rate_limit(
        agent._credential_pool, model=agent.model)


def _switch_provider(
    agent: Any, api_error: Exception, classified: Any, _retry: TurnRetryState, v: ClassifiedErrorVerdict,
    error_context: Any,
) -> Optional[PostFallbackTransition]:
    """Move to the next provider of the fallback chain when this failure calls for it, unless the primary has an
    opted-in retry left: then ``v.primary_wait`` is set and nothing moves."""
    if _wants_eager_fallback(agent, classified, v):
        reset_at = error_context.get("reset_at") if isinstance(error_context, dict) else None
        if reset_at is None and _classified_context(classified).get("usage_window"):
            # Bench the refused model until the plan resets, not just the default cooldown.
            reset_at = _usage_window_reset_context(agent).get("reset_at")
        v.primary_wait = claim_primary_retry(
            agent, _retry, classified, reset_at, retry_after=provider_retry_after_seconds(api_error))
        if v.primary_wait is not None:
            return None
        agent._buffer_diagnostic_status(_eager_fallback_status(
            classified, classified.reason == FailoverReason.upstream_rate_limit,
            classified.reason in _TRANSPORT_FAILURE_REASONS))
        switched = activate_fallback_transition(
            agent, FallbackResume.RESTART_ATTEMPT, retry=_retry, reason=classified.reason, reset_at=reset_at)
        if switched is not None:
            return switched
    # A 401/403 surviving credential refresh means a broken credential or endpoint:
    # escalate to the fallback chain once; None -> terminal handling. A verdict that opts out
    # (a missing CLI login no other provider can fix, #132337) fails closed instead.
    if (
        not classified.is_auth
        or not classified.should_fallback
        or _retry.auth_failover_attempted
        or agent._fallback_index >= len(agent._fallback_chain)
    ):
        return None
    _retry.auth_failover_attempted = True
    agent._buffer_diagnostic_status(
        "🔐 Authentication failed and could not be refreshed — switching to fallback provider...")
    return activate_fallback_transition(agent, FallbackResume.RESTART_ATTEMPT, retry=_retry, reason=classified.reason)


def route_classified_error(
    agent: Any, api_error: Exception, classified: Any, _retry: TurnRetryState, *, error_msg: str,
    error_context: Any, recovered_with_pool: bool, base_url: Any, model: Any,
    messages: list[dict[str, Any]], api_messages: Any, system_message: Any,
    active_system_prompt: Any, conversation_history: Any, retry_count: int, max_retries: int,
    compression_attempts: int, max_compression_attempts: int, api_call_count: int,
    effective_task_id: Any,
) -> ClassifiedErrorVerdict:
    """Ordered (load-bearing) recovery steps between classification and overflow handling:
    compaction-disabled overflow → terminal error (output-cap errors exempt); Anthropic
    long-context tier 429 → cap at 200k and compress; eager fallback for rate-limit/billing
    (immediately) and transport failures (after 1 retry) unless credential-pool rotation may
    still recover (upstream-aggregator 429s always fall back); persistent 401/403 → fallback
    chain once; genuine Nous 429 → cross-session breaker + re-enter the loop exactly once."""
    from agent.compaction.turn.admission import decision_session

    v = ClassifiedErrorVerdict(
        action="fallthrough", result=None, status_code=_extract_status_code(api_error), messages=messages,
        active_system_prompt=active_system_prompt, conversation_history=conversation_history,
        retry_count=retry_count, max_retries=max_retries, compression_attempts=compression_attempts,
        provider_overflow_recovery_pending=False, is_rate_limited=False, wrapped_output_cap_budget=None,
        is_zai_coding_overload=False,
    )
    output_cap_budget = parse_available_output_tokens_from_error(error_msg)
    # ``compression.enabled: false`` forbids every automatic trigger, incl. these overflow recovery paths; error
    # out on the session's ``disabled`` verdict (synced from the agent's flag). Output-cap errors exempt.
    if (
        classified.reason in CONTEXT_PRESSURE_REASONS
        and output_cap_budget is None and not is_output_cap_error(error_msg)
        and not decision_session(agent).policy.enabled
    ):
        v.end("return", compaction_disabled_result(
            agent, messages, conversation_history, api_call_count, overflow_reason=classified.reason.value,
        ))
        return v
    if classified.reason == FailoverReason.long_context_tier and _recover_long_context_tier(
        agent, classified, _retry, v, error_msg=error_msg, api_messages=api_messages, system_message=system_message,
        max_compression_attempts=max_compression_attempts, api_call_count=api_call_count,
        effective_task_id=effective_task_id,
    ):
        return v

    v.is_rate_limited = classified.reason in _RATE_LIMIT_REASONS
    # Some gateways wrap an upstream "[400]: max_tokens (...) exceeds model's maximum output tokens (...)" as
    # HTTP 429, which classifies as rate_limit. Another provider or a plain retry can't fix that request shape, but
    # the output-cap clamp downstream can, in one retry (#72281).
    if classified.reason == FailoverReason.rate_limit:
        v.wrapped_output_cap_budget = output_cap_budget
    # Z.AI overload 429s classify `overloaded`, which `is_rate_limited` excludes. Detect
    # directly so the long backoff runs, and raise the ceiling to reach it.
    v.is_zai_coding_overload = is_zai_coding_overload_error(base_url=str(base_url), model=model, error=api_error)
    if v.is_zai_coding_overload:
        v.max_retries = max(max_retries, zai_coding_overload_retry_ceiling())
    if (switched := _switch_provider(agent, api_error, classified, _retry, v, error_context)) is not None:
        v.retry_count, v.compression_attempts = switched.restart_counters
        v.end("break")
    # Nous Portal: a genuine account-level 429 is recorded to a shared file so ALL
    # sessions back off; an upstream capacity 429 typically succeeds on a normal retry.
    elif (
        agent.provider == "nous"
        and classified.reason == FailoverReason.rate_limit
        and not recovered_with_pool
        and _is_genuine_nous_rate_limit(agent, api_error, error_context, classified)
    ):
        # Re-enter the loop exactly once so the top-of-loop Nous guard runs
        # (retry_count = max_retries would skip it entirely).
        v.retry_count = max(0, v.max_retries - 1)
        v.end("continue")
    return v
