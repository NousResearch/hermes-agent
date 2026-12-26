"""Negative caches that let idle gateway watchers skip unchanged profile stores."""

import contextlib
from types import SimpleNamespace

from agent.subagents import auto_resume
from gateway.run_idle_gates import state_db_signature


def test_auto_resume_negative_cache_reopens_only_after_state_db_changes(tmp_path, monkeypatch):
    (tmp_path / "state.db").write_bytes(b"initial")
    scope = SimpleNamespace(profile_dir=tmp_path)
    opens = []
    owes = False

    @contextlib.contextmanager
    def _reader(_profile_dir):
        opens.append(1)
        yield SimpleNamespace(coordination=SimpleNamespace(has_owed_subagents=lambda: owes))

    import persistence_assembly

    auto_resume._OWES_ABSENT.clear()
    monkeypatch.setattr(auto_resume, "_db", lambda: scope)
    monkeypatch.setattr(persistence_assembly, "store_exists", lambda _scope: True)
    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", _reader)
    try:
        assert auto_resume._owes_any() is False
        assert auto_resume._owes_any() is False
        assert len(opens) == 1
        with open(tmp_path / "state.db", "ab") as handle:
            handle.write(b"written")
        assert auto_resume._owes_any() is False
        assert len(opens) == 2
    finally:
        auto_resume._OWES_ABSENT.clear()


def test_state_db_signature_tracks_wal_writes(tmp_path):
    (tmp_path / "state.db").write_bytes(b"db")
    first = state_db_signature(tmp_path)
    (tmp_path / "state.db-wal").write_bytes(b"wal")
    second = state_db_signature(tmp_path)
    assert second != first
    with open(tmp_path / "state.db-wal", "ab") as handle:
        handle.write(b"more")
    assert state_db_signature(tmp_path) != second
