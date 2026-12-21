"""RoutingIndexState: the routing index's typed state, and SessionStore's ``_<field>`` view of it."""

import threading
from types import SimpleNamespace

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule, run_state_machine_as_test

from gateway.session import SessionStore
from gateway.session_routing_state import RoutingIndexState, SessionStoreHost, _StateField
from persistence.core.io_guard import MemoryLock

SIDS = ("s1", "s2", "s3")
keys, sids = st.sampled_from("abcd"), st.sampled_from(SIDS)


class RoutingIndexMachine(RuleBasedStateMachine):
    """Every ``*_locked`` mutation, checked against a plain model of the routes, counters and fences."""

    def __init__(self) -> None:
        super().__init__()
        self.state = RoutingIndexState()
        self.gen = self.last_full = self.persisted = 0
        self.live: dict[str, str] = {}
        self.held: dict[str, str] = {}
        self.revisions: dict[str, int] = {}
        self.fences: dict[str, tuple[int, str]] = {}

    @rule(key=keys, sid=sids, held=st.booleans())
    def set_route(self, key: str, sid: str, held: bool) -> None:
        if held:
            self.state.unparsed_routes[key], self.held[key] = {"session_id": sid}, sid
        else:
            self.state.entries[key], self.live[key] = SimpleNamespace(session_id=sid), sid  # ty: ignore[invalid-assignment]

    @rule(key=keys)
    def bump(self, key: str) -> None:
        self.gen += 1
        assert self.state.bump_key_revision_locked(key) == self.gen
        self.revisions[key] = self.gen

    @rule(key=keys)
    def fence(self, key: str) -> None:
        self.gen += 1
        assert self.state.fence_route_locked(key, f"{key}@{self.gen}") == self.gen
        self.fences = {k: f for k, f in self.fences.items() if f[0] > self.persisted}  # covered by a full save
        self.fences[key], self.revisions[key] = (self.gen, f"{key}@{self.gen}"), self.gen

    @rule()
    def full_snapshot(self) -> None:
        self.gen += 1
        assert self.state.next_full_snapshot_generation_locked() == self.gen
        self.last_full = self.gen

    @rule(data=st.data())
    def full_save_lands(self, data: st.DataObject) -> None:
        self.state.persisted_routing_generation = self.persisted = data.draw(st.integers(self.persisted, self.gen))

    @rule(dropped=st.lists(keys, max_size=3))
    def drop(self, dropped: list[str]) -> None:
        self.state.drop_routes_locked(dropped)
        for index in (self.live, self.held, self.revisions, self.fences):
            for key in dropped:
                index.pop(key, None)

    @rule(db_loaded=st.booleans(), baseline=st.sampled_from([None, {}]), floor=st.integers(0, 20))
    def load_flags(self, db_loaded: bool, baseline: dict | None, floor: int) -> None:
        state = self.state
        state.routing_db_loaded, state.routing_fallback_baseline, state.db_replace_floor = db_loaded, baseline, floor

    @invariant()
    def matches_model(self) -> None:
        state = self.state
        assert (state.routing_generation, state.last_full_snapshot_generation) == (self.gen, self.last_full)
        assert {k: e.session_id for k, e in state.entries.items()} == self.live
        assert {k: d["session_id"] for k, d in state.unparsed_routes.items()} == self.held
        assert (state.key_revisions, state.key_persistence_fences) == (self.revisions, self.fences)

    @invariant()
    def route_keys_name_live_then_held_routes_once(self) -> None:
        for sid in SIDS:
            found = self.state.route_keys_for_sessions_locked({sid})
            live = [k for k, s in self.live.items() if s == sid]
            assert found[:len(live)] == live
            assert sorted(found) == sorted({k for k, s in [*self.live.items(), *self.held.items()] if s == sid})

    @invariant()
    def db_replace_needs_a_reconciled_load(self) -> None:
        state = self.state
        fallback_only = state.routing_fallback_baseline is not None
        assert state.awaits_db_reconcile is (not state.routing_db_loaded and fallback_only)
        for generation in (0, state.db_replace_floor, state.db_replace_floor + 1):
            allowed = generation > state.db_replace_floor if state.routing_db_loaded else not fallback_only
            assert state.db_index_replace_allowed(generation) is allowed


def test_routing_index_state_machine():
    run_state_machine_as_test(
        RoutingIndexMachine, settings=settings(max_examples=40, stateful_step_count=20, deadline=None))


def test_a_bare_store_reads_default_state_and_writes_through():
    store = object.__new__(SessionStore)
    assert isinstance(store._lock, MemoryLock)
    assert (store._entries, store._loaded, store._unparsed_routes, store._rows_pending) == ({}, False, {}, set())
    store._lock = lock = threading.RLock()
    store._routing_db_loaded = True
    assert store._state.lock is lock and store._state.routing_db_loaded is True
    assert store._state is store._state


def test_a_forwarder_naming_no_state_field_fails_at_class_creation():
    with pytest.raises(TypeError, match="names no RoutingIndexState field"):
        type("Broken", (SessionStoreHost,), {"_no_such_field": _StateField[int]()})
