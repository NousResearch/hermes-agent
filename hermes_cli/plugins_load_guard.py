"""The abandoned-load guard behind :class:`hermes_cli.plugins.PluginContext`.

A plugin's ``register()`` runs on a worker bounded by ``plugins.load_timeout_seconds``. When it
overruns, the loader marks the context abandoned (``PluginContext._abandon_load``) and sweeps what it
registered, but the worker thread may still be executing ``register()``; every registrar it reaches
afterwards must be a no-op, or the late registration lands in registries the failure path already
swept (#108139). ``hermes_cli.plugins`` applies :func:`ignore_registrars_after_abandoned_load` to
``PluginContext`` once, after its last registrar is defined.
"""

from __future__ import annotations

import logging
from functools import partial, update_wrapper, wraps

logger = logging.getLogger("hermes_cli.plugins")


def _has_publication(ctx) -> bool:
    records = getattr(ctx._manager, "_publication_index", None)
    if not records or ctx.manifest.source != "user":
        return False
    from hermes_cli.plugins_revision import publication_id

    return publication_id(records.get(ctx.plugin_id)) is not None


def _managed_handler(handler, stage):
    if not callable(handler):
        if stage is not None:
            # Let staging mark the candidate refused even if register() catches the error.
            return handler
        raise TypeError("Tool handler must be callable")
    # A module holds its own functions. Give the registry an independent lifetime
    # while preserving introspection and ToolRegistry's ownership check via partial.func.
    return update_wrapper(partial(handler), handler)


def _ignore_after_abandoned_load(method):
    """Turn one registrar into a no-op once the context's load timed out."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if getattr(self, "_load_abandoned", False):
            logger.warning(
                "Plugin '%s' called %s() after its load timed out; ignored", self.manifest.name,
                method.__name__,
            )
            return None
        stage = getattr(self, "_stage_registration", None)
        if method.__name__ == "register_tool" and (stage is not None or _has_publication(self)):
            if len(args) >= 4:
                args = (*args[:3], _managed_handler(args[3], stage), *args[4:])
            elif "handler" in kwargs:
                kwargs["handler"] = _managed_handler(kwargs["handler"], stage)
        if stage is not None:
            return stage(method, *args, **kwargs)
        return method(self, *args, **kwargs)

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
