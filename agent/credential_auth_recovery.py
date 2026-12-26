"""Credential-pool recovery for an auth failure (401/403) on the dispatched credential.

Nous answers bursts of ``401 {"error": "authentication required"}`` for agent keys that are
still unexpired and valid a few seconds later. Re-minting cannot fix a server-side blip, and
each forced refresh redeems the single-use refresh token, so a Nous 401 episode gets exactly
ONE forced refresh. Any later 401 in the same turn (or a refresh that handed back the bearer
that just failed) waits out ``TRANSIENT_AUTH_BACKOFF_S`` and retries with the store's current
key, adopting a peer's rotation but never POSTing again. A dead grant (refresh rejected)
still fails fast through rotation, and so does an entitlement 403.

:func:`refresh_after_401` is the one-shot per-provider refresh of the credential in hand after a 401,
shared by the turn loop and the prompt-cache keep-alive: it decides and refreshes, and hands the
user-facing lines back instead of printing them, because the keep-alive runs on a timer thread
between turns where nothing may print into the chat.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from functools import partial
from typing import Any, Optional

from agent.error_classifier import FailoverReason

# Waits before each retry of an unexpired Nous key that keeps answering 401 (~50 s in total).
TRANSIENT_AUTH_BACKOFF_S = (5.0, 15.0, 30.0)
# Cap same-entry OAuth refreshes on a persistent auth failure, else a single-entry pool re-mints forever.
_MAX_AUTH_REFRESH_ATTEMPTS = 2
# Immediate retries with a peer-rotated key per Nous 401 episode; past it, the bounded backoff.
_MAX_FAST_ADOPTIONS = 2
_ACTIVITY_TOUCH_S = 30.0
# A 401 this long after the episode's last one starts a new episode (one more refresh allowed):
# hour-long turns must still recover from a key revoked later in the same turn.
_EPISODE_IDLE_S = 120.0


@dataclass(frozen=True)
class AuthRefresh:
    """What :func:`refresh_after_401` did. ``refreshed``: a new credential is live, retry the request.
    ``notes``: what the turn loop tells the user, in order, as ``(kind, text)``; kinds are ``status``
    (buffered retry status), ``print``, ``nous_401`` and ``anthropic_401`` (the provider's diagnostics)."""

    refreshed: bool
    notes: tuple[tuple[str, str], ...] = ()


def key_was_judged(classified: Any) -> bool:
    """Whether a rejected request's classified error judged the credential at all: a 401 relaying a
    connect failure is classified ``timeout`` (the proxy never reached its upstream, #154682), so no
    refresh is due for it."""
    return classified.reason is not FailoverReason.timeout


def refresh_after_401(agent: Any, api_error: Exception, retry: Any, status_code: Optional[int]) -> AuthRefresh:
    """Per-provider one-shot credential refresh on a 401 (codex/xai, vertex, nous, a profile's
    ``refresh_runtime_credentials``, anthropic) and xAI's stale-token 403. ``retry`` is the attempt's
    ``TurnRetryState``: each provider's guard fires once per attempt. Runs under the agent's
    credential-refresh lock."""
    from agent.client_lifecycle import credential_refresh_lock
    from agent.turn_recovery_codex import _is_xai_bad_credentials_403

    if status_code != 401 and not _is_xai_bad_credentials_403(agent.provider, status_code, api_error):
        return AuthRefresh(False)
    with credential_refresh_lock(agent):
        return _refresh_after_401(agent, retry, status_code)


def _refresh_after_401(agent: Any, retry: Any, status_code: Optional[int]) -> AuthRefresh:
    from agent.conversation_loop import _credential_refresh_profile

    notes: list[tuple[str, str]] = []
    if (agent.api_mode == "codex_responses" and agent.provider in {"openai-codex", "xai-oauth"}
            and not retry.codex_auth_retry_attempted):
        retry.codex_auth_retry_attempted = True
        if agent._try_refresh_codex_client_credentials(force=True):
            label = "xAI OAuth" if agent.provider == "xai-oauth" else "Codex"
            return AuthRefresh(True, (("status", f"🔐 {label} auth refreshed after {status_code}. Retrying request..."),))
    if agent.api_mode == "chat_completions" and agent.provider == "vertex" and not retry.vertex_auth_retry_attempted:
        retry.vertex_auth_retry_attempted = True
        if agent._try_refresh_vertex_client_credentials():
            return AuthRefresh(True, (("status", "🔐 Vertex AI token refreshed after 401. Retrying request..."),))
    if (agent.api_mode in ("chat_completions", "anthropic_messages") and agent.provider == "nous"
            and not retry.nous_auth_retry_attempted):
        retry.nous_auth_retry_attempted = True
        # The pool already spent this episode's one forced refresh (and its backoff retries):
        # a second force here would redeem the rotating grant again for a server-side 401.
        if not nous_pool_refreshed_this_turn(agent) and agent._try_refresh_nous_client_credentials(force=True):
            return AuthRefresh(True, (("status", "🔐 Nous agent key refreshed after 401. Retrying request..."),))
        notes.append(("nous_401", ""))
    if not retry.provider_auth_refresh_attempted and (profile := _credential_refresh_profile(agent)) is not None:
        retry.provider_auth_refresh_attempted = True
        if agent._try_refresh_provider_runtime_credentials(reason="unauthorized"):
            from agent.provider_route_hooks import ask_on_error_path
            notice = ask_on_error_path(profile, "credential_refresh_notice", "", reason="unauthorized") or (
                f"{profile.display_name or profile.name} credentials refreshed after 401. Retrying request...")
            return AuthRefresh(True, (*notes, ("status", "🔐 " + notice)))
    if (agent.api_mode == "anthropic_messages" and hasattr(agent, "_anthropic_api_key")
            and not retry.anthropic_auth_retry_attempted):
        retry.anthropic_auth_retry_attempted = True
        if agent._try_refresh_anthropic_client_credentials() or agent._refresh_anthropic_after_401():
            return AuthRefresh(True, (*notes, ("print", "🔐 Anthropic credentials refreshed after 401. Retrying request...")))
        notes.append(("anthropic_401", ""))
    return AuthRefresh(False, tuple(notes))


def _ra():
    import run_agent
    return run_agent


def _episode(agent: Any, provider: str, entry_id: Optional[str]) -> dict[str, Any]:
    """Per-turn auth-failure state for one pool entry (the turn loop resets the map)."""
    if getattr(agent, "_auth_pool_refresh_counts", None) is None:
        agent._auth_pool_refresh_counts = {}
    now = time.monotonic()
    episode = agent._auth_pool_refresh_counts.get((provider, entry_id))
    if episode is None or now - episode["last"] > _EPISODE_IDLE_S:
        episode: dict[str, Any] = {"refreshes": 0, "waits": 0}
        agent._auth_pool_refresh_counts[(provider, entry_id)] = episode
    episode["last"] = now
    return episode


def end_auth_episodes(agent: Any) -> None:
    """A served response proves the credential authenticates, so the next non-Nous 401 starts a fresh
    episode. Nous episodes are kept (``nous_pool_refreshed_this_turn`` reads them)."""
    counts = getattr(agent, "_auth_pool_refresh_counts", None) or {}
    agent._auth_pool_refresh_counts = {key: state for key, state in counts.items() if key[0] == "nous"}


def nous_pool_refreshed_this_turn(agent: Any) -> bool:
    """True once the pool spent this turn's forced Nous refresh (the singleton path must not re-POST)."""
    counts = getattr(agent, "_auth_pool_refresh_counts", None) or {}
    return any(key[0] == "nous" and state.get("refreshes") for key, state in counts.items())


def _interruptible_wait(agent: Any, seconds: float) -> bool:
    """Sleep in 200 ms slices; False when the user interrupted."""
    deadline = time.monotonic() + seconds
    next_touch = time.monotonic() + _ACTIVITY_TOUCH_S
    while time.monotonic() < deadline:
        if getattr(agent, "_interrupt_requested", False):
            return False
        time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        if time.monotonic() >= next_touch:
            agent._touch_activity("waiting out a Nous 401 on a valid key")
            next_touch = time.monotonic() + _ACTIVITY_TOUCH_S
    return True


def _entry_for(pool: Any, credential_id: Optional[str], api_key_hint: Optional[str]) -> Any:
    entries = pool.entries()
    if credential_id:
        found = next((e for e in entries if e.id == credential_id), None)
        if found is not None:
            return found
    return next((e for e in entries if api_key_hint and e.runtime_api_key == api_key_hint), None)


def _key_fp(key: Optional[str]) -> str:
    return hashlib.sha256((key or "").encode()).hexdigest()[:16]


def _adopt_peer_rotated_key(agent: Any, pool: Any, episode: dict[str, Any], *, failed_key: Optional[str],
                            entry_id: Optional[str]) -> bool:
    """Re-read the store (under its lock); when it holds a key this episode has not seen fail, a peer
    process rotated the grant: swap it in so the retry goes out at once (no refresh POST, no
    backoff). At most ``_MAX_FAST_ADOPTIONS`` per episode, never after a stop request, never back to
    a key that already failed, never onto an unapproved route; otherwise False (the bounded backoff
    takes over). A store that keeps changing is not proof of a newer key."""
    failed = episode.setdefault("failed_keys", set())
    if failed_key:
        failed.add(_key_fp(failed_key))
    if (getattr(agent, "_interrupt_requested", False) or not failed_key
            or episode.get("adoptions", 0) >= _MAX_FAST_ADOPTIONS):
        return False
    entry = _entry_for(pool, entry_id, failed_key)
    if entry is None:
        return False
    synced = pool._sync_nous_entry_from_auth_store(entry)
    key = getattr(synced, "runtime_api_key", None)
    if not key or _key_fp(key) in failed or not _approved_nous_route(agent, synced):
        return False
    episode["adoptions"] = episode.get("adoptions", 0) + 1
    _ra().logger.info("Credential auth failure — pool entry %s: adopted the key a peer process rotated in", entry_id)
    return agent._swap_credential(synced) is not False


def _approved_nous_route(agent: Any, entry: Any) -> bool:
    """A synchronized row may carry a stored inference URL; a retry may only move the key onto the
    route the agent already uses, the user's ``NOUS_INFERENCE_BASE_URL`` override, or an allowlisted
    Nous host. A non-canonical stored URL keeps the current route (the swap is refused)."""
    from hermes_cli.auth_nous import _nous_inference_env_override, _validate_nous_inference_url_from_network
    from hermes_cli.route_identity import normalize_route_base_url
    url = getattr(entry, "runtime_base_url", None)
    if not url:
        return True  # no stored URL: _swap_credential keeps the agent's own route
    target = normalize_route_base_url(url)
    current, override = getattr(agent, "base_url", None), _nous_inference_env_override()
    if (current and normalize_route_base_url(current) == target) or (
            override and normalize_route_base_url(override) == target):
        return True
    if _validate_nous_inference_url_from_network(url):
        return True
    _ra().logger.warning("Credential auth failure — not moving the Nous key to the stored route %s (not an "
                         "approved Nous inference host); keeping the current route", url)
    return False


def _retry_after_backoff(agent: Any, pool: Any, episode: dict[str, Any], *, failed_key: Optional[str],
                         entry_id: Optional[str], credential_id: Optional[str], has_retried_429: bool):
    """Wait out a server-side 401 on an unexpired key, then retry with the store's current key."""
    log = _ra().logger
    step = episode["waits"]
    if step >= len(TRANSIENT_AUTH_BACKOFF_S):
        log.warning(
            "Credential auth failure persists for pool entry %s after one refresh and %s "
            "backoff retries — treating as unrecoverable and allowing fallback to activate.",
            entry_id, step)
        return False, has_retried_429
    wait = TRANSIENT_AUTH_BACKOFF_S[step]
    episode["waits"] = step + 1
    log.info(
        "Credential auth failure on an unexpired key for pool entry %s — transient 401, "
        "retrying in %.0fs (backoff %s/%s, no further refresh)",
        entry_id, wait, step + 1, len(TRANSIENT_AUTH_BACKOFF_S))
    agent._vprint(
        f"{agent.log_prefix}🔐 Nous rejected a still-valid key (transient); retrying in {wait:.0f}s...",
        force=True, diagnostic=True)
    if not _interruptible_wait(agent, wait):
        # Not recovered: the caller's interrupt check then aborts (or redirects) the turn. A
        # True here re-sends the request, and the retry loop never re-checks the interrupt.
        return False, has_retried_429
    # A peer process may have rotated meanwhile: adopt what the store holds now (no POST).
    entry = _entry_for(pool, credential_id or entry_id, failed_key)
    if entry is not None:
        synced = pool._sync_nous_entry_from_auth_store(entry)
        # An unapproved stored route is not taken: the retry keeps the agent's current key and route.
        if _approved_nous_route(agent, synced) and agent._swap_credential(synced) is False:
            return False, has_retried_429
    return True, has_retried_429


def claude_subscription_denied(provider, status_code, error_context) -> bool:
    # The broader entitlement guard also covers generic 403s and other providers.
    if status_code != 403 or provider not in ("anthropic", "claude-subscription-directsdk-experimental"):
        return False
    if not isinstance(error_context, dict):
        return False
    text = " ".join(str(error_context.get(k) or "").lower() for k in ("message", "reason", "code", "error"))
    return ("oauth authentication is currently not allowed for this organization" in text
            or "your organization has disabled claude subscription access for claude code" in text
            or "oauth_not_allowed_for_organization" in text)


def recover_auth_failure(agent, pool, *, status_code, has_retried_429, error_context, api_key_hint,
                         credential_id, rotate_and_swap):
    from agent.agent_runtime_helpers import _is_entitlement_403
    log = _ra().logger
    if claude_subscription_denied(agent.provider, status_code, error_context):
        # A retry starts the answer over. Never replay text already delivered to a consumer.
        if not getattr(agent, "_current_streamed_assistant_text", ""):
            rotate = partial(pool.rotate_denied_subscription, endpoint_url=agent.base_url)
            if rotate_and_swap(403, "Claude subscription denied", rotate=rotate):
                return True, False
        return False, has_retried_429
    if _is_entitlement_403(agent, status_code, error_context):
        log.info(
            "Credential %s — entitlement-shaped 403 from %s; "
            "skipping pool refresh (account lacks subscription, "
            "not a transient auth failure).", status_code if status_code is not None else "auth",
            agent.provider or "provider",
        )
        return False, has_retried_429
    provider = agent.provider
    # Only a 401 is the "valid key refused" shape worth backing off on; a non-entitlement 403
    # keeps the capped-refresh path and fails fast.
    nous = provider == "nous" and status_code == 401
    failed = _entry_for(pool, credential_id, api_key_hint) if nous else pool._identify_failed_entry(
        credential_id, api_key_hint)
    entry_id = getattr(failed, "id", None) or (credential_id if nous else None)
    if nous:
        episode = _episode(agent, provider, entry_id)
        if episode["refreshes"] >= 1:
            # The one forced refresh of this episode already happened: never re-redeem the grant.
            # A key a peer rotated in meanwhile is retried at once (bounded); a stop request ends it.
            if getattr(agent, "_interrupt_requested", False):
                return False, has_retried_429
            if _adopt_peer_rotated_key(agent, pool, episode, failed_key=api_key_hint,
                                       entry_id=entry_id or credential_id):
                return True, has_retried_429
            return _retry_after_backoff(
                agent, pool, episode, failed_key=api_key_hint, entry_id=entry_id,
                credential_id=credential_id, has_retried_429=has_retried_429)
    # At the cap the pool may still adopt a bearer a peer rotated, but it never POSTs again.
    target = entry_id or credential_id
    capped = not nous and bool(target) and _episode(agent, provider, target)["refreshes"] >= _MAX_AUTH_REFRESH_ATTEMPTS
    # Refresh the entry that supplied the failing key, not current(): refreshing a healthy entry
    # burns its single-use refresh token for a failure it never had.
    refresh_kwargs = {"api_key_hint": api_key_hint}
    if entry_id or credential_id:
        refresh_kwargs["credential_id"] = entry_id or credential_id
    if capped:
        refresh_kwargs["allow_post"] = False
    refreshed = pool.try_refresh_matching(**refresh_kwargs)
    if refreshed is None:
        if capped:
            log.warning(
                "Credential auth failure persists after %s refreshes for pool entry %s — "
                "rotating to another entry, or allowing fallback to activate.",
                _MAX_AUTH_REFRESH_ATTEMPTS, entry_id or credential_id)
        label = "auth persists after refresh" if capped else "auth refresh failed"
        # Bench the capped row with the provider's reason; a row already DEAD stays DEAD.
        return (True, False) if rotate_and_swap(401, label, bench=capped) else (False, has_retried_429)
    refreshed_id = getattr(refreshed, "id", None)
    if nous:
        episode = _episode(agent, provider, refreshed_id or entry_id)
        episode["refreshes"] += 1
        if api_key_hint and getattr(refreshed, "runtime_api_key", None) == api_key_hint:
            # The "refresh" handed back the bearer that just failed: replaying it at once is
            # the 1.5 s give-up; it is a valid key the server is refusing, so back off instead.
            return _retry_after_backoff(
                agent, pool, episode, failed_key=api_key_hint, entry_id=refreshed_id,
                credential_id=credential_id, has_retried_429=has_retried_429)
    elif refreshed_id is not None:
        state = _episode(agent, provider, refreshed_id)
        state["refreshes"] += 1
        if not target and state["refreshes"] > _MAX_AUTH_REFRESH_ATTEMPTS:
            return False, has_retried_429
    log.info("Credential auth failure — refreshed pool entry %s", refreshed_id or "?")
    if agent._swap_credential(refreshed) is False:
        return False, has_retried_429
    return True, has_retried_429
