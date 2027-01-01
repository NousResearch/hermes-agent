"""Chat completions against llama-server (sibling of ``chat_completion_helpers``).

Which requests go to llama-server, the turn-start health check that lets a recovered server try
again past the stale breaker, and the live load / prompt-reading notice shown before the first
token.
"""

from __future__ import annotations

import http.client
import json
import logging
import urllib.request
from typing import Optional
from urllib.parse import urlparse, urlsplit

from utils import env_int

logger = logging.getLogger(__name__)


def _streams_llamacpp(agent) -> bool:
    """True when this agent's chat requests go to llama-server: the managed server, or a
    ``llamacpp`` provider endpoint. These requests always stream and ask for prompt progress
    (unless the user turned streaming off in config). A non-streamed request can't be cancelled
    through the router, so it would keep the server busy after Hermes gives up on it."""
    if getattr(agent, "api_mode", "") not in ("", "chat_completions"):
        return False
    from hermes_cli.local_runtime.capabilities import is_managed_provider

    return is_managed_provider(str(getattr(agent, "provider", "") or ""), str(getattr(agent, "base_url", "") or ""))


def stale_giveup() -> int:
    """Consecutive stale attempts after which calls fail at once; 0 turns the breaker off."""
    return env_int("HERMES_STREAM_STALE_GIVEUP", 5)


def _local_server_answers(agent) -> bool:
    """True when the llama-server behind *agent* answers ``/health`` within a few seconds."""
    parts = urlsplit(str(getattr(agent, "base_url", "") or ""))
    if not parts.scheme or not parts.hostname:
        return False
    # "localhost" can resolve to ::1 first and wait out a timeout on a server bound to IPv4.
    netloc = parts.netloc.replace("localhost", "127.0.0.1", 1) if parts.hostname == "localhost" else parts.netloc
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{parts.scheme}://{netloc}/health", timeout=3) as response:
            return response.status == 200
    except (OSError, ValueError, http.client.HTTPException):
        return False


def _custom_loopback_chat_endpoint(agent) -> bool:
    """True for a loopback chat-completions endpoint Hermes does not manage itself (e.g. sglang)."""
    if getattr(agent, "api_mode", "") not in ("", "chat_completions"):
        return False
    parts = urlsplit(str(getattr(agent, "base_url", "") or ""))
    return (parts.hostname or "").lower() in {"127.0.0.1", "localhost", "::1"}


def retry_recovered_local_server(agent) -> bool:
    """Turn start: probe a local server's ``/health`` before trusting a stale streak.

    Managed llama-server keeps its one-attempt recovery (the router answers ``/health`` even
    while its model is stuck, so one more stale attempt shuts the breaker again). An
    unmanaged loopback provider such as sglang is otherwise locked out forever by the stale
    breaker: a positive health check proves the server is back, so clear the streak and let
    the turn run normally. A failed probe leaves the streak untouched.
    """
    from agent.chat_completion_helpers import _stale_streak

    streak = _stale_streak(agent)
    if streak <= 0:
        return False
    if _streams_llamacpp(agent):
        giveup = stale_giveup()
        if giveup <= 0 or streak < giveup or not _local_server_answers(agent):
            return False
        logger.info("Local model server answers its health check after %d stale attempts; trying once more.", streak)
        agent._consecutive_stale_streams = giveup - 1
        return True
    if _custom_loopback_chat_endpoint(agent):
        if not _local_server_answers(agent):
            logger.info("Loopback model server health probe failed after %d stale attempt(s); keeping the stale streak.", streak)
            return False
        logger.info("Loopback model server answers its health check after %d stale attempt(s); clearing the local stale streak.", streak)
        agent._consecutive_stale_streams = 0
        return True
    return False


def _managed_local_load_notice(agent, api_kwargs: dict) -> Optional[str]:
    """Live phase notice ("⏳ loading <model> into memory — N%" / "⚙ processing
    prompt — P%") while the managed local server works before the first token;
    None when neither applies. Otherwise a cold load reads as a generic stall."""
    try:
        base = str(getattr(agent, "base_url", "") or "")
        if not base:
            return None
        from agent.chat_completion_helpers import estimate_request_context_tokens
        from hermes_cli.local_runtime.load_progress import get_loading_progress, get_prefill_progress
        from hermes_cli.local_runtime.supervisor import state_path
        state = json.loads(state_path().read_text(encoding="utf-8-sig"))
        managed = urlparse(str(state.get("base_url", ""))).netloc.lower()
        if not managed or urlparse(base).netloc.lower() != managed:
            return None
        model = str(api_kwargs.get("model", ""))
        progress = get_loading_progress().get(model)
        if progress is not None:
            return (f"⏳ loading {model} into memory — {progress['percent']}% "
                "(responses start once the model is loaded)")
        prefill = get_prefill_progress(model)
        if prefill is None:
            return None
        processed = int(prefill["processed"])
        total = estimate_request_context_tokens(api_kwargs)
        if total and total >= processed:
            return f"⚙ processing prompt — {max(0, min(100, round(processed / total * 100)))}%"
        # Counter past the estimate (estimator undercounted): no honest denominator, label-only.
        return "⚙ processing prompt"
    except Exception:
        # A status line must never break the stream it describes.
        logger.debug("local load notice unavailable", exc_info=True)
        return None
