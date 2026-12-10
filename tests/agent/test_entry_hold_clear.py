"""Clear is a scoped CAS operation, not a stale snapshot overwrite."""
import json
from types import SimpleNamespace

import pytest

from agent.fallback.holds import EntryHolds, RouteCooldowns, RouteUnavailable
from persistence_assembly import open_persistence, profile_scope

EPOCH = 1_900_000_000.0


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.fallback.holds.time.time", lambda: EPOCH)
    store = open_persistence(profile_scope(home=tmp_path / "profile"))
    store.ready()
    yield store
    store.close()


@pytest.mark.parametrize("clear_first", [False, True])
def test_clear_record_cas_collision_preserves_linearized_order(store, clear_first):
    owner = RouteCooldowns(store, {"provider": "fixture", "model": "model"})
    other = RouteCooldowns(store, {"provider": "other", "model": "other"})
    owner.holds.record(owner.primary, EPOCH + 3600)
    other.holds.record(other.primary, EPOCH + 3600)
    repo = store.state_meta
    raced = []

    def replace(key, expected, value):
        if not raced:
            raced.append(True)
            if clear_first:
                EntryHolds(repo).clear_provider("fixture")
            else:
                other.holds.record(other.primary, EPOCH + 7200)
        return repo.replace(key, expected, value)

    writer = EntryHolds(SimpleNamespace(get=repo.get, replace=replace))
    writer.providers[owner.primary] = "fixture"
    if clear_first:
        writer.record(owner.primary, EPOCH + 7200)  # newer failure AFTER the clear may hold again
        assert EntryHolds(repo).remaining(owner.primary) == 7200
    else:
        writer.clear_provider("fixture")
        assert owner.holds.remaining(owner.primary) == 0
        assert other.holds.remaining(other.primary) == 7200
    assert raced == [True]


def test_clear_revokes_cached_monotonic_hold_after_epoch_pruned(store, monkeypatch):
    owner = RouteCooldowns(store, {"provider": "fixture", "model": "model"})
    mono = [100.0]
    monkeypatch.setattr("hermes_time.deadline_clock", lambda: mono[0])
    owner.holds.record(owner.primary, EPOCH + 3600)
    monkeypatch.setattr("agent.fallback.holds.time.time", lambda: EPOCH + 10000)
    mono[0] += 10
    assert owner.holds.remaining(owner.primary) == 3590
    EntryHolds(store.state_meta).clear_provider("fixture")
    assert owner.holds.remaining(owner.primary) == 0


def test_v1_deadline_survives_migration_and_binds_provider_on_read(store):
    owner = RouteCooldowns(store, {"provider": "fixture", "model": "model"})
    raw = json.dumps({"version": 1, "entries": {owner.primary: EPOCH + 3600}})
    store.state_meta.set("fallback:cooldowns:v1", raw)
    with pytest.raises(RouteUnavailable):
        EntryHolds(store.state_meta).clear_provider("fixture")
    assert store.state_meta.get("fallback:cooldowns:v1") == raw
    assert owner.holds.remaining(owner.primary) == 3600
    state = json.loads(store.state_meta.get("fallback:cooldowns:v1"))
    assert state["version"] == 2
    assert state["providers"][owner.primary] == "fixture"
    EntryHolds(store.state_meta).clear_provider("fixture")
    assert owner.holds.remaining(owner.primary) == 0
