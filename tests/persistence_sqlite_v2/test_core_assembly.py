"""``persistence_assembly`` wiring of the sqlite-v2 provider (spec 036 task w1-core, MD-01): a profile's configured
provider picks the backend, stores of both providers live side by side, and a new store reports its health."""

from __future__ import annotations

from pathlib import Path

import pytest

import persistence_assembly
from persistence import ProfileScope
from persistence.core.admin import AdminUnsupported
from persistence.sqlite_v2 import _backend, _holder, _registry


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


def _scope(home: Path) -> ProfileScope:
    return persistence_assembly.profile_scope(home=home)


def _v2_home(tmp_path: Path, name: str, provider: str = "sqlite-v2") -> Path:
    home = tmp_path / name
    home.mkdir()
    (home / "config.yaml").write_text(f"persistence:\n  provider: {provider}\n", encoding="utf-8")
    return home


def test_assembly_opens_sqlite_v2_beside_legacy_and_sweeps_both(tmp_path: Path):
    v2_home = _v2_home(tmp_path, "v2")
    legacy_home = _v2_home(tmp_path, "legacy", provider="sqlite")
    with persistence_assembly.open_persistence(_scope(v2_home), eager=True) as new, \
            persistence_assembly.open_persistence(_scope(legacy_home), eager=True) as old:
        new.require_open()
        assert type(new._bound_store()).__module__ == "persistence.sqlite_v2._backend"
        assert type(old._bound_store()).__module__ == "persistence.sqlite._backend"
        assert (v2_home / "projections.db").exists() and not (legacy_home / "projections.db").exists()
        assert type(persistence_assembly.storage_health(_scope(v2_home))).__name__ == "V2StorageHealth"
        assert type(persistence_assembly.storage_health(_scope(legacy_home))).__name__ == "SQLiteStorageHealth"
        assert persistence_assembly.storage_health(_scope(v2_home)).probe().status == "ok"
        with persistence_assembly.live_stores() as handles:
            kinds = {h.scope.hermes_home_key: type(h._bound_store()).__module__ for h in handles}
        assert kinds[_scope(v2_home).hermes_home_key] == "persistence.sqlite_v2._backend"
        assert kinds[_scope(legacy_home).hermes_home_key] == "persistence.sqlite._backend"
        with persistence_assembly.open_persistence_reader(v2_home / "state.db") as reader:
            assert reader.read_only and type(reader._bound_store()).__name__ == "SQLiteV2Store"
        with persistence_assembly.open_long_read(new) as long:
            assert long is not new and long.read_only
            assert type(long._bound_store()).__name__ == "SQLiteV2Store"
        admin = persistence_assembly.open_store_admin(_scope(v2_home))
        assert isinstance(admin, AdminUnsupported) is (not _backend._ADMIN)    # until the admin doors register
        holder = new._bound_store().holder()
        legacy_holder = old._bound_store().holder()
        assert persistence_assembly.close_stores_under(v2_home) == 1
        assert holder.closed and not legacy_holder._closed_by_close_all
        reopened = new._bound_store().holder()                 # a swept store opens again on its next touch
        assert reopened is not holder and not reopened.closed
        assert persistence_assembly.close_all_stores() == 2
        assert legacy_holder._closed_by_close_all and reopened.closed and reopened._closed_by_close_all


def test_assembly_refuses_an_unknown_provider_and_reports_health_for_a_new_store(tmp_path: Path):
    bad = _v2_home(tmp_path, "bad", provider="sqlite-v3")
    with pytest.raises(ValueError, match="sqlite-v2"):
        persistence_assembly.open_persistence(_scope(bad), eager=True)
    fresh = _v2_home(tmp_path, "fresh")
    health = persistence_assembly.storage_health(_scope(fresh))
    assert health.probe().detail == "not initialized" and not persistence_assembly.store_exists(_scope(fresh))
    assert persistence_assembly.transcript_write_patience_s() == _holder.TRANSCRIPT_WRITE_PATIENCE_S
