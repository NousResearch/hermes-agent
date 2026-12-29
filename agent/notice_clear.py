"""Delivering a ``notification.clear`` to a driver's ``notice_clear_callback`` (agent emit and the CLI's gateway relay)."""

import functools
import inspect


@functools.lru_cache(maxsize=256)
def _signature_takes_scope(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):  # a builtin without a signature (``list.append``): one argument
        return False
    return any(p.kind is p.VAR_KEYWORD or (p.name == "scope" and p.kind is not p.POSITIONAL_ONLY) for p in params)


def deliver_notice_clear(callback, key, scope=None) -> None:
    """Call a driver's ``notice_clear_callback`` exactly once: with ``scope=`` (``NotificationClearPayload.scope``)
    when its signature takes it (looked up once per function), else with the key alone (a legacy one-argument
    callback). An error inside the callback propagates to the caller; it is never retried another way."""
    fn = getattr(callback, "__func__", callback)
    try:
        takes_scope = scope is not None and _signature_takes_scope(fn)
    except TypeError:  # an unhashable callable object: read its signature uncached
        takes_scope = scope is not None and _signature_takes_scope.__wrapped__(fn)
    if takes_scope:
        callback(key, scope=scope)
    else:
        callback(key)
