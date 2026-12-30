"""The environment of a gateway started for another profile: by an update, ``gateway restart --all``, ...

It is built from the launching command's own environment, and a key the user's shell exported may be
that gateway's only copy, also when the launcher's config.yaml names the key as a credential. So
``strip_launch_profile_env`` leaves such a name in place inside :func:`restart_environment`; every
other child built for another profile loses it.

A module of its own: an update can pair this release's caller with the previous release's
``terminal_backends.local``, which has no such rule and needs no telling.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_RESTARTING: ContextVar[bool] = ContextVar("hermes_sibling_gateway_restart", default=False)


@contextmanager
def restart_environment() -> Iterator[None]:
    token = _RESTARTING.set(True)
    try:
        yield
    finally:
        _RESTARTING.reset(token)


def building_restart_environment() -> bool:
    return _RESTARTING.get()
