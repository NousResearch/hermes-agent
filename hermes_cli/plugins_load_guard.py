"""The abandoned-load guard behind :class:`hermes_cli.plugins.PluginContext`.

A plugin's ``register()`` runs on a worker bounded by ``plugins.load_timeout_seconds``. When it
overruns, the loader marks the context abandoned (``PluginContext._abandon_load``) and sweeps what it
registered, but the worker thread may still be executing ``register()``; every registrar it reaches
afterwards must be a no-op, or the late registration lands in registries the failure path already
swept (#108139). ``hermes_cli.plugins`` applies :func:`ignore_registrars_after_abandoned_load` to
``PluginContext`` once, after its last registrar is defined.
"""

from __future__ import annotations

import contextlib
import logging
from functools import wraps

logger = logging.getLogger("hermes_cli.plugins")


def _unwind_late_registration(ctx, before_len: int) -> None:
    """Dispose only handles created by *ctx* during a registrar call that raced with timeout/unload
    abandonment (never touches handles created by a newer reloaded generation of the same plugin)."""
    staged = getattr(ctx, "_staged", None)
    if isinstance(staged, list):
        staged.clear()
    owned = getattr(ctx, "_owned_handles", None)
    if not isinstance(owned, list):
        return
    manager = getattr(ctx, "_manager", None)
    lock = getattr(manager, "_registration_lock", None)
    with lock if lock is not None else contextlib.nullcontext():
        stray = [h for h in owned[before_len:] if getattr(h, "active", False)]
    if not stray:
        return
    forget = getattr(manager, "_forget_registrations", None)
    if callable(forget):
        forget(stray)
    dispose = getattr(manager, "_dispose_registrations", None)
    if callable(dispose):
        dispose(stray)
    else:
        for handle in reversed(stray):
            handle.dispose()


def _ignore_after_abandoned_load(method):
    """Turn one registrar into a no-op once the context's load timed out or was unloaded.
    Runs without holding a lock across the registrar body so a plugin property that hangs inside a
    registrar cannot block ``_abandon_load()`` or defeat ``plugins.load_timeout_seconds`` (#175013);
    any handle created by this context during the call is unwound as soon as the call returns."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if getattr(self, "_load_abandoned", False):
            logger.warning(
                "Plugin '%s' called %s() after its load timed out; ignored", self.manifest.name,
                method.__name__,
            )
            return None
        from hermes_cli.plugins_ledger import _ACTIVE_LOAD_CTX
        owned = getattr(self, "_owned_handles", None)
        before_len = len(owned) if isinstance(owned, list) else 0
        token = _ACTIVE_LOAD_CTX.set(self)
        try:
            result = method(self, *args, **kwargs)
        finally:
            _ACTIVE_LOAD_CTX.reset(token)
        if getattr(self, "_load_abandoned", False):
            _unwind_late_registration(self, before_len)
            return None
        return result

    return wrapped


def ignore_registrars_after_abandoned_load(cls: type) -> None:
    """Guard every mutating entry point plugins reach through ``ctx`` during register(): each
    ``register_*``, ``subscribe`` and ``on_unload`` that ``cls`` defines or inherits from a mixin.
    Applied by name over the MRO, so the guard cannot drift from the surface as registrars or
    mixins are added."""
    names = {name for klass in cls.__mro__ for name in vars(klass)
             if name.startswith("register_") or name in {"subscribe", "on_unload"}}
    for name in sorted(names):
        if callable(method := getattr(cls, name)):
            setattr(cls, name, _ignore_after_abandoned_load(method))
