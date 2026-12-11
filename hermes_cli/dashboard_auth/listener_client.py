"""The Nous Portal client the listener this process serves signs in with instead of the configured one.

The gateway's Webapp listener signs browsers in with the client Web Access registered for it
(``hermes_cli.webapp_access.sign_in_client``), so the dashboard's ``HERMES_DASHBOARD_OAUTH_CLIENT_ID``
keeps the redirect URI its own sign-in needs. Plugin discovery imports the bundled Nous sign-in
plugin under a module name of its own, so the plugin and the gateway meet here: the plugin offers
its provider swap when discovery loads it (:func:`offer`), and reads :func:`current` whenever it
builds its provider, a plugin reload included.
"""
from __future__ import annotations

import contextlib
import logging
from typing import Callable, Iterator, Optional

_log = logging.getLogger(__name__)
_current: Optional[tuple[str, str]] = None
_stack: list[tuple[object, tuple[str, str]]] = []
_active_restore: Optional[Callable[[], None]] = None
_swap: Optional[Callable[[], Callable[[], None]]] = None
_swap_owner: Optional[str] = None
_pause_depth: int = 0


def current() -> Optional[tuple[str, str]]:
    """``(client_id, portal_url)`` while a listener signs in with its own client, else None."""
    return _current


def offer(swap: Callable[[], Callable[[], None]], *, owner: Optional[str] = None) -> None:
    """Called by the Nous sign-in plugin as discovery loads it: ``swap()`` puts its provider on the
    :func:`current` client in place of the registered one and returns the undo."""
    global _swap, _swap_owner
    _swap = swap
    _swap_owner = owner


def clear_offer(owner: str) -> None:
    """Withdraw a previously offered swap owned by *owner* (e.g. when that auth plugin is disabled)."""
    global _swap, _swap_owner, _active_restore, _current
    if _swap_owner != owner:
        return
    restore, _active_restore = _active_restore, None
    _swap = None
    _swap_owner = None
    _current = None
    if restore is not None:
        restore()


@contextlib.contextmanager
def paused() -> Iterator[None]:
    """Temporarily tear down any active listener-client swap while auth plugins refresh.

    Plugins re-register their own base providers with ``current() is None`` so ownership-ledger
    disposal and re-registration act on the base provider; on exit, any still-active override on
    ``_stack`` is re-applied if a swap is still offered.
    """
    global _current, _active_restore, _pause_depth
    if _pause_depth == 0:
        restore, _active_restore = _active_restore, None
        _current = None
        if restore is not None:
            restore()
    _pause_depth += 1
    try:
        yield
    finally:
        _pause_depth -= 1
        if _pause_depth == 0:
            if _stack and _swap is not None:
                _current = _stack[-1][1]
                try:
                    _active_restore = _swap()
                except Exception:  # health: allow BLE001 -- keep auth refresh intact if re-applying swap fails
                    _current = None
                    _log.warning("listener_client: failed to re-apply swap after pause", exc_info=True)
            else:
                _current = None


def _apply_top() -> None:
    """Reconcile ``_current`` and the active provider swap with the top of ``_stack``."""
    global _current, _active_restore
    restore, _active_restore = _active_restore, None
    if restore is not None:
        restore()
    if not _stack or _swap is None or _pause_depth > 0:
        _current = None
        return
    _current = _stack[-1][1]
    _active_restore = _swap()


def use(client_id: str, portal_url: str) -> Optional[Callable[[], None]]:
    """Sign in with *client_id* on *portal_url* until the returned undo runs, which puts the
    configured provider (or none) back. None, changing nothing, where the Nous sign-in plugin is
    not loaded (``plugins.disabled``). Stack-backed and idempotent so out-of-order undos during
    hot rebinds never restore a retired listener's client."""
    if _swap is None:
        return None
    token = object()
    _stack.append((token, (client_id, portal_url)))
    try:
        _apply_top()
    except BaseException:
        for idx in range(len(_stack) - 1, -1, -1):
            if _stack[idx][0] is token:
                del _stack[idx]
                break
        try:
            _apply_top()
        except Exception:  # health: allow BLE001 -- preserve original swap exception while logging rollback failure
            _log.warning("listener_client: failed to restore prior client after swap error", exc_info=True)
        raise

    def undo() -> None:
        was_top = bool(_stack and _stack[-1][0] is token)
        removed = False
        for idx in range(len(_stack) - 1, -1, -1):
            if _stack[idx][0] is token:
                del _stack[idx]
                removed = True
                break
        if removed and was_top:
            _apply_top()

    return undo
