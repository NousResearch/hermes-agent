"""Sender authorization never waits on a secret-source pull while it runs on the event loop (#152902).

``GatewayRunner._under_authorization_profile`` enters the transport profile's scope so the check reads
that profile's allowlist. Off the loop it hydrates as before. On the loop it reads what is already
loaded or prepared: the inbound path prepares the transport scope off-loop first
(``profile_scope_prefetch.prefetched_profile_scopes``), so its source-backed allowlist values stay
profile-local. A home nobody loaded yet is pulled on a worker thread for the next check instead of
freezing every profile's messages for the length of its own vault fetch.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("gateway.run")
_WARMING: set[str] = set()
_WARMING_LOCK = threading.Lock()


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _warm(home: Path, key: str) -> None:
    from gateway.run import _load_profile_secret_scope

    try:
        _load_profile_secret_scope(home)
    except BaseException:  # health: allow BLE001 -- a background warm-up; the next check retries inline off-loop
        logger.debug("Background secret-source pull for %s failed", home, exc_info=True)
    finally:
        with _WARMING_LOCK:
            _WARMING.discard(key)


def _warm_off_loop(home: Path) -> None:
    """Start one background pull for *home* unless it is loaded or one already runs."""
    from hermes_cli.env_loader import secret_sources_loaded
    from hermes_constants import hermes_home_key

    if secret_sources_loaded(home):
        return
    key = hermes_home_key(home)
    with _WARMING_LOCK:
        if key in _WARMING:
            return
        _WARMING.add(key)
    from agent.memory_provider import spawn_context_thread

    spawn_context_thread(_warm, args=(home, key), name="authz-secret-warm").start()


def run_under_authorization_home(authorization_home: Any, check: Callable[[], Any]) -> Any:
    """Run *check* under *authorization_home*'s profile scope (or unscoped when it is None)."""
    if authorization_home is None:
        return check()
    from gateway.run import _profile_runtime_scope

    home = Path(authorization_home)
    on_loop = _on_event_loop()
    if on_loop:
        _warm_off_loop(home)
    with _profile_runtime_scope(home, hydrate_secrets=not on_loop):
        return check()


async def authorize_with_prepared_scope(runner: Any, source: Any, **kwargs: Any) -> bool:
    """``runner._is_user_authorized_for_source`` for an async handler that did not come through the inbound
    path: the transport profile's scope is prepared off-loop first (as ``run_inbound`` does), so a
    source-backed allowlist a reset dropped is pulled before the check, never skipped by it."""
    from gateway.profile_scope_prefetch import prefetched_profile_scopes

    async with prefetched_profile_scopes([runner._authorization_home_for_source(source)]):
        return runner._is_user_authorized_for_source(source, **kwargs)
