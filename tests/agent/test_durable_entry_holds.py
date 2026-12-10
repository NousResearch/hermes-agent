"""Bounded timers, profile isolation, and simultaneous cross-process CAS writers."""
import json
import multiprocessing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.fallback.holds import EntryHolds, RouteCooldowns, RouteUnavailable, entry_id
from persistence_assembly import open_persistence, profile_scope

EPOCH = 1_900_000_000.0
KEY = entry_id("fixture", "primary", "model")


@pytest.fixture
def holds(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.fallback.holds.time.time", lambda: EPOCH)
    store = open_persistence(profile_scope(home=tmp_path / "profile"))
    store.ready()
    yield EntryHolds(store.state_meta), store
    store.close()


@pytest.mark.parametrize("value", [None, "bad", float("nan"), float("inf"), True, -1, EPOCH - 1, 1_900_003_600_000])
def test_unknown_malformed_or_expired_reset_is_exactly_five_minutes(holds, value):
    timer, store = holds
    assert timer.record(KEY, value) == 300
    raw = json.loads(store.state_meta.get("fallback:cooldowns:v1"))
    assert raw["entries"][KEY] == EPOCH + 300


def test_known_reset_max_merge_expiry_and_other_profile(holds, tmp_path, monkeypatch):
    timer, store = holds
    assert timer.record(KEY, EPOCH + 7200) == 7200
    assert timer.record(KEY, None) == 7200
    reopened = EntryHolds(store.state_meta)
    assert reopened.record(KEY, EPOCH + 60) == 7200
    other = open_persistence(profile_scope(home=tmp_path / "other-profile"))
    try:
        assert EntryHolds(other.state_meta).remaining(KEY) == 0
    finally:
        other.close()
    monkeypatch.setattr("agent.fallback.holds.time.time", lambda: EPOCH + 7200)
    assert EntryHolds(store.state_meta).remaining(KEY) == 0
    assert json.loads(store.state_meta.get("fallback:cooldowns:v1"))["entries"] == {}


def test_forward_wall_jump_does_not_shorten_process_local_hold(holds, monkeypatch):
    timer, _ = holds
    mono = [100.0]
    monkeypatch.setattr("hermes_time.deadline_clock", lambda: mono[0])
    assert timer.record(KEY, EPOCH + 3600) == 3600
    monkeypatch.setattr("agent.fallback.holds.time.time", lambda: EPOCH + 10000)
    mono[0] += 10
    assert timer.remaining(KEY) == 3590


@pytest.mark.parametrize("raw", ["not json", "[]", '{"version":2,"entries":{}}',
                                 '{"version":1,"entries":{"invalid":12}}'])
def test_corrupt_state_never_opens_route(holds, raw):
    timer, store = holds
    store.state_meta.set("fallback:cooldowns:v1", raw)
    with pytest.raises(RouteUnavailable):
        timer.remaining(KEY)


def test_store_failure_and_cas_exhaustion_do_not_mean_available():
    repo = Mock()
    repo.get.side_effect = OSError("fixture store unavailable")
    with pytest.raises(OSError):
        EntryHolds(repo).remaining(KEY)
    repo.get.side_effect = None
    repo.get.return_value = None
    repo.replace.return_value = False
    with pytest.raises(RouteUnavailable, match="contention"):
        EntryHolds(repo).record(KEY, EPOCH + 3600)


def test_full_state_keeps_active_holds_instead_of_evicting(holds):
    timer, store = holds
    entries = {entry_id("fixture", str(i), "m"): EPOCH + 3600 for i in range(256)}
    raw = json.dumps({"version": 1, "entries": entries})
    store.state_meta.set("fallback:cooldowns:v1", raw)
    with pytest.raises(RouteUnavailable, match="unavailable"):
        timer.record(KEY, EPOCH + 7200)
    assert json.loads(store.state_meta.get("fallback:cooldowns:v1"))["entries"] == entries


def test_opaque_identity_uses_config_labels_not_endpoint_or_secret(holds):
    _, store = holds
    owner = RouteCooldowns(store, {"provider": "custom", "requested_provider": "custom:one", "model": "m"})
    other = RouteCooldowns(store, {"provider": "custom", "requested_provider": "custom:two", "model": "m"})
    assert owner.primary != other.primary
    auto = RouteCooldowns(store, {"provider": "fixture", "requested_provider": "auto", "model": "m"})
    canonical = RouteCooldowns(store, {"provider": "fixture", "requested_provider": "fixture", "model": "m"})
    assert auto.primary == canonical.primary
    entry = {"provider": "custom:backup", "model": "m", "name": "named", "api_key": "ignored", "base_url": "ignored"}
    assert owner.candidate(entry, 0) == owner.candidate(entry, 4)
    assert owner.candidate(entry, 0) == owner.candidate({**entry, "api_key": "changed", "base_url": "changed"}, 0)
    unnamed = {"provider": "custom:backup", "model": "m"}
    assert owner.candidate(unnamed, 0) == owner.candidate(unnamed, 4)
    assert owner.candidates(SimpleNamespace(
        _fallback_chain=[unnamed, {**unnamed, "base_url": "different"}, entry])) == [None, None, owner.candidate(entry, 2)]


def _simultaneous_write(home, barrier, reset, prune):
    """Force both processes to read the same old value before their first CAS."""
    import time
    store = open_persistence(profile_scope(home=home))
    store.ready()
    repo = store.state_meta
    first = True

    def get(key):
        nonlocal first
        value = repo.get(key)
        if first:
            first = False
            barrier.wait(timeout=20)
        return value

    old_time = time.time
    time.time = lambda: EPOCH
    try:
        timer = EntryHolds(SimpleNamespace(get=get, replace=repo.replace))
        if prune:
            timer.update()
        else:
            timer.record(KEY, reset)
    finally:
        time.time = old_time
        store.close()


@pytest.mark.parametrize("prune", [False, True])
def test_cross_process_first_create_max_merge_and_prune_collision(tmp_path, prune):
    home = tmp_path / "collision-profile"
    store = open_persistence(profile_scope(home=home))
    store.ready()
    if prune:
        store.state_meta.set("fallback:cooldowns:v1", json.dumps({"version": 1, "entries": {KEY: EPOCH - 1}}))
    store.close()
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    children = [ctx.Process(target=_simultaneous_write, args=(home, barrier, EPOCH + seconds, prune and i == 0))
                for i, seconds in enumerate((300, 7200))]
    for child in children:
        child.start()
    for child in children:
        child.join(timeout=30)
        if child.is_alive():
            child.kill()
            child.join()
        assert child.exitcode == 0
    store = open_persistence(profile_scope(home=home))
    try:
        assert json.loads(store.state_meta.get("fallback:cooldowns:v1"))["entries"][KEY] == EPOCH + 7200
    finally:
        store.close()
