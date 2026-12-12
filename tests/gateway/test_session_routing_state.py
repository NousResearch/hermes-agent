"""RoutingIndexState: the routing index's typed state, and SessionStore's ``_<field>`` view of it."""

import threading

import pytest

from gateway.session import SessionStore
from gateway.session_routing_state import RoutingIndexState, SessionStoreHost, _StateField
from persistence.core.io_guard import MemoryLock


def test_a_bare_store_reads_default_state_and_writes_through():
    store = object.__new__(SessionStore)
    assert isinstance(store._lock, MemoryLock)
    assert (store._entries, store._loaded, store._unparsed_routes, store._rows_pending) == ({}, False, {}, set())
    lock = threading.RLock()
    store._lock = lock
    store._routing_db_loaded = True
    assert store._state.lock is lock and store._state.routing_db_loaded is True
    assert store._state is store._state


def test_dropping_a_route_clears_held_copy_revision_and_fence():
    state = RoutingIndexState()
    state.unparsed_routes["held"] = {"session_id": "s1"}
    state.fence_route_locked("held", "{}")
    state.bump_key_revision_locked("live")
    assert state.route_keys_for_sessions_locked({"s1"}) == ["held"]
    state.drop_routes_locked(["held", "live"])
    assert (state.unparsed_routes, state.key_revisions, state.key_persistence_fences) == ({}, {}, {})


def test_a_fence_drops_fences_a_full_save_already_covered():
    state = RoutingIndexState()
    old = state.fence_route_locked("a", "{}")
    state.persisted_routing_generation = old
    new = state.fence_route_locked("b", "{}")
    assert state.key_persistence_fences == {"b": (new, "{}")}
    assert state.last_full_snapshot_generation == 0 < old < new == state.routing_generation


def test_a_forwarder_naming_no_state_field_fails_at_class_creation():
    with pytest.raises(TypeError, match="names no RoutingIndexState field"):
        type("Broken", (SessionStoreHost,), {"_no_such_field": _StateField[int]()})
