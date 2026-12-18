"""Two backend handles on one ``state.db`` racing ``record_delegation_dispatch`` for the last report slot: the count
and the insert share one ``BEGIN IMMEDIATE`` write, so exactly one dispatch lands and the other is refused
``delegation_capacity`` with nothing written."""

from __future__ import annotations

import threading

from persistence import AuthorityRefusal, DelegationId
from persistence.authority import coordination as coordination_spec
from persistence.authority.coordination import OwnerStamp
from persistence.sqlite import SQLiteBackend
from tests.persistence_sqlite.conftest import store_for

CAP = 3


def _dispatch(coord, did: str) -> None:
    coord.record_delegation_dispatch(delegation_id=DelegationId(did), origin_session="route", origin_ui_session_id="ui",
                                     parent_session_id=None, dispatched_at=1.0, owner=OwnerStamp(pid=1, started_at=1),
                                     task={"goal": "g"})


def test_two_handles_racing_for_the_last_slot_land_exactly_one(backend, scope_a, monkeypatch):
    monkeypatch.setattr(coordination_spec, "DELEGATION_MAX_DURABLE_PENDING", CAP)
    first = backend.open(scope_a).coordination
    for i in range(CAP - 1):
        _dispatch(first, f"held-{i}")
    second_backend = SQLiteBackend({scope_a.hermes_home_key: store_for(scope_a)})
    try:
        second = second_backend.open(scope_a).coordination
        gate, outcomes = threading.Barrier(2), {}

        def race(coord, did: str) -> None:
            gate.wait()
            try:
                _dispatch(coord, did)
                outcomes[did] = "ok"
            except AuthorityRefusal as exc:
                outcomes[did] = exc.reason

        threads = [threading.Thread(target=race, args=pair) for pair in ((first, "racer-a"), (second, "racer-b"))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        assert sorted(outcomes.values()) == ["delegation_capacity", "ok"]
        loser = next(did for did, outcome in outcomes.items() if outcome != "ok")
        assert first.get_delegation(delegation_id=DelegationId(loser)) is None
        assert len(first.list_inflight_delegations()) == CAP
    finally:
        second_backend.close()
