"""Shared metrics: store owns SQLite/export, route classifies model attempts,
delivery bounds deferred writes, tasks reconciles crashes, install_origin tags installs.

Load the store lazily: it consumes the contract, which imports the route, delivery
and task vocabularies from this package during its own initialization.
"""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .store import SharedMetricsStore, drain_deferring_stores

__all__ = ["SharedMetricsStore", "drain_deferring_stores"]


def __getattr__(name: str):
    if name in __all__:
        from . import store

        return getattr(store, name)
    raise AttributeError(name)
