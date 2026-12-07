"""Shared OpenRouter daily-free allowance evidence for the same credential."""

from __future__ import annotations

import hashlib
import logging
import re
import time

from agent.credential_pool_timestamps import _parse_absolute_timestamp
from hermes_constants import get_default_hermes_root, get_hermes_home
from utils import atomic_write_text, base_url_host_matches

logger = logging.getLogger(__name__)
ALLOWANCE_SCOPE = "openrouter_free_daily"
_REASON_PREFIX = "rate limit exceeded: free-models-per-day"
_DAILY_LIMIT_MESSAGE = re.compile(r"^rate limit exceeded: free-models-per-day(?:-(?:high|low)-balance)?(?=$|[\s.,;:])")


def is_free_model(model: str | None) -> bool:
    normalized = (model or "").strip().lower()
    return normalized.endswith(":free") or normalized == "openrouter/free"


def daily_free_reset_at(body: dict, headers: dict) -> float | None:
    """Read an explicit OpenRouter daily-free rejection and its provider reset."""
    error = body.get("error", body)
    if not isinstance(error, dict):
        return None
    if not _DAILY_LIMIT_MESSAGE.match(str(error.get("message") or "").strip().lower()):
        return None
    metadata = error.get("metadata")
    nested = metadata.get("headers") if isinstance(metadata, dict) else None
    now = time.time()
    for source in (nested, headers):
        if not source:
            continue
        lowered = {str(k).lower(): v for k, v in source.items()} if hasattr(source, "items") else {}
        reset = _parse_absolute_timestamp(lowered.get("x-ratelimit-reset"))
        if reset is not None and now < reset <= now + 25 * 3600:
            return reset
    return None


def _state_path(api_key: str):
    root = get_default_hermes_root(home=get_hermes_home())
    identity = hashlib.sha256(api_key.encode()).hexdigest()
    return root / "rate_limits" / f"openrouter-free-{identity}.reset"


def record_daily_free_limit(api_key: str, reset_at: float) -> None:
    """Share a verified expiry across profiles and processes using this credential."""
    if not isinstance(api_key, str) or not api_key or reset_at <= time.time():
        return
    from hermes_cli.auth import _auth_lock_holder_for, _file_lock

    try:
        path = _state_path(api_key)
        guard = path.with_suffix(".lock")
        with _file_lock(guard, _auth_lock_holder_for(guard), 0.5, "OpenRouter daily-limit lock busy"):
            if reset_at > (_active_reset_at(path) or 0):
                atomic_write_text(path, str(reset_at), mode=0o600)
    except OSError:
        logger.debug("Could not persist the OpenRouter free-limit reset")


def active_daily_free_limit(model: str | None, api_key: str, base_url: str) -> float | None:
    """Check the same free allowance without contacting the provider."""
    if not is_free_model(model) or not isinstance(api_key, str) or not api_key:
        return None
    if not base_url_host_matches(str(base_url or ""), "openrouter.ai"):
        return None
    try:
        return _active_reset_at(_state_path(api_key))
    except OSError:
        return None


def _active_reset_at(path) -> float | None:
    try:
        reset = float(path.read_text())
    except (FileNotFoundError, ValueError):
        return None
    now = time.time()
    return reset if now < reset <= now + 25 * 3600 else None


class DailyFreeLimitActive(Exception):
    """A request was deferred locally using already-verified quota evidence."""

    status_code = 429

    def __init__(self, reset_at: float):
        super().__init__("OpenRouter daily free allowance is still exhausted")
        self.body = {"error": {
            "message": _REASON_PREFIX,
            "metadata": {"headers": {"X-RateLimit-Reset": reset_at}},
        }}


def check_client(client, model: str | None) -> None:
    reset = active_daily_free_limit(model, getattr(client, "api_key", ""), getattr(client, "base_url", ""))
    if reset is not None:
        raise DailyFreeLimitActive(reset)
