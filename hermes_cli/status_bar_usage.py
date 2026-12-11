"""The opt-in ``weekly_usage`` status-bar field (``wk 49%``): the share of the provider's weekly
allowance already spent.

The number comes from the provider's usage API (:mod:`agent.account_usage`), so the bar never
fetches it on the render path. It reads the shared cache (:mod:`agent.account_usage_cache`) and
asks for a background refresh, which that cache throttles to one try per provider every
``REFRESH_AFTER_S``. The segment stays hidden instead of guessing: before the first fetch lands,
for a provider without a usage API, for a reading with no account-wide weekly window, for a
credential pool of several credentials, and for a snapshot past the cache's staleness bound. A
failed read, a reading that is not a number among them, hides it too and logs a warning with its
traceback; the same failure repeating stays quiet until a read succeeds.

A provider whose usage API answers with windows but no weekly one (an OpenRouter key with a credit
limit) is asked again only once that reading goes stale. One that answers with no windows at all
(an Anthropic API key, an OpenRouter key without a limit) leaves the cache nothing to store, so it
is asked again every ``REFRESH_AFTER_S``.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

logger = logging.getLogger(__name__)

# Labels Hermes's usage fetchers give a provider's account-wide weekly window: Anthropic's
# ``seven_day`` ("Current week"), Codex's 7-day window and plugin providers such as OpenCode Go
# (``opencode-go``, "Weekly"). Model-scoped weeks (Anthropic's Opus/Sonnet) never stand for the account.
WEEKLY_WINDOW_LABELS = frozenset({"Current week", "Weekly"})
# The cached reading belongs to one login, so a pool of this many credentials gets none: it may not
# be the one serving the session (the /model picker's rule for its usage gauge).
MULTI_CREDENTIAL_POOL_SIZE = 2
# Readings arrive as floats: 7.000000000000001 is 7%, not a sliver over it, before rounding up.
_FLOAT_NOISE_DECIMALS = 6

# The failure hiding each provider's segment, as ``module.qualname``. A repaint runs every second,
# so a lasting failure warns once; a different one, or the same one back after a good read, warns again.
_hidden_by: dict[str, str] = {}


def weekly_window(snapshot: Optional[AccountUsageSnapshot]) -> Optional[AccountUsageWindow]:
    """The account-scoped weekly window that carries a reading, or None."""
    for window in (snapshot.windows if snapshot else ()):
        if (window.scope == "account" and window.label in WEEKLY_WINDOW_LABELS
                and window.used_percent is not None):
            return window
    return None


def weekly_usage_percent(provider: Optional[str], credential_pool: Any = None) -> Optional[int]:
    """Percent of *provider*'s weekly allowance spent, rounded up so the bar never understates how
    close the wall is; None while unknown. *credential_pool* is the session's in-memory pool, if any.
    Never waits on the network, and never raises: it runs on every repaint, where a failure would
    cost the whole bar."""
    try:
        percent = _cached_weekly_usage_percent(provider, credential_pool)
    except Exception as error:
        failure = f"{type(error).__module__}.{type(error).__qualname__}"
        if _hidden_by.get(str(provider)) != failure:
            _hidden_by[str(provider)] = failure
            logger.warning("weekly usage segment hidden for provider %r", provider, exc_info=True)
        return None
    _hidden_by.pop(str(provider), None)
    return percent


def _cached_weekly_usage_percent(provider: Optional[str], credential_pool: Any) -> Optional[int]:
    from agent.account_usage_cache import (
        cached_account_usage, has_account_usage, refresh_account_usage_async, snapshot_is_stale,
    )

    if not provider or not has_account_usage(provider) or _pooled_credentials(credential_pool) >= MULTI_CREDENTIAL_POOL_SIZE:
        return None
    snapshot = cached_account_usage(provider)
    fresh = not snapshot_is_stale(snapshot)
    window = weekly_window(snapshot) if fresh else None
    if fresh and window is None:
        return None  # this provider reports no weekly window: ask again once the reading goes stale
    refresh_account_usage_async([provider])
    if window is None:
        return None
    # NaN or infinity raises here, after the refresh request: the caller warns, and a fresh
    # reading is already on its way.
    return max(0, min(100, math.ceil(round(float(window.used_percent), _FLOAT_NOISE_DECIMALS))))


def _pooled_credentials(credential_pool: Any) -> int:
    return credential_pool.entry_count() if credential_pool is not None else 0
