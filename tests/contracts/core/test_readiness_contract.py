"""Contract cases for ``PersistenceStore.ready``: the eager open every store handle has, which ``open_persistence(eager=True)`` calls."""

from __future__ import annotations

import pytest

from persistence import PersistenceError


def test_ready_opens_the_store_and_changes_nothing_in_it(backend, scope_a, scope_b):
    store = backend.open(scope_a)
    assert store.ready() is None
    store.state_meta.set("ready-key", "value")
    # CONTRACT: it may be asked again at any time, on any handle, and keeps what is stored.
    store.ready()
    backend.open(scope_a).ready()
    assert store.state_meta.get("ready-key") == "value"
    assert store.sessions.count_sessions() == 0
    # CONTRACT: it opens this profile's store only.
    assert backend.open(scope_b).health.initialized() is False


def test_ready_refuses_once_the_backend_closed(backend, scope_a):
    store = backend.open(scope_a)
    store.ready()
    backend.close()
    # CONTRACT: a closed backend is never opened again through a handle kept from it.
    with pytest.raises((RuntimeError, PersistenceError)):
        store.ready()
