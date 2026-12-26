"""Negative caches that let idle gateway watchers skip unchanged profile stores."""

import asyncio
import contextlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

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


@pytest.mark.asyncio
async def test_failed_hook_consent_sync_is_retried_on_next_tick(tmp_path, monkeypatch):
    from gateway.run import GatewayRunner

    runner = GatewayRunner.__new__(GatewayRunner)
    calls = []
    home = tmp_path / "home"
    home.mkdir()
    runner._hook_consent_homes = lambda: {home}

    def _resync(homes, seen):
        calls.append(1)
        return {} if len(calls) == 1 else {str(next(iter(homes))): ("ok",)}

    runner._resync_changed_hook_consent = _resync
    runner._hook_consent_signatures = {}

    await runner._sync_hooks_on_consent_change()
    assert runner._hook_consent_quick_sig is None
    await runner._sync_hooks_on_consent_change()
    assert len(calls) == 2
    assert runner._hook_consent_quick_sig is not None


@pytest.mark.asyncio
async def test_remote_config_change_is_reconciled_every_tick(monkeypatch):
    from gateway.run import GatewayRunner

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = SimpleNamespace(loaded_from_home=True)
    runner._primary_platform_home = lambda: Path("/nonexistent")
    runner._primary_profile_name = "default"
    runner._primary_platform_signature = "remote-v1"
    runner._unreadable_signatures = {}
    # A stale local-file cache must not gate remote config (which has no local config file).
    runner._primary_platform_quick_sig = (None, None)
    runner._primary_platform_quick_at = 0.0
    reconciled = []

    async def _reconcile(profile, *, reason):
        reconciled.append(reason)

    runner.reconcile_profile_platforms = _reconcile
    signatures = iter(("remote-v2", "remote-v3"))
    monkeypatch.setattr("gateway.run_profile_reconcile.profile_serve_signature",
                        lambda _home: next(signatures))
    monkeypatch.setattr("hermes_cli.config_backend.supports_file_tooling", lambda: False)

    def _unexpected_stat(*_args):
        raise AssertionError("remote config must not be gated on local file stats")

    monkeypatch.setattr("gateway.run_profile_reconcile._quick_file_sig", _unexpected_stat)

    await runner._reconcile_primary_platforms_if_changed()
    await runner._reconcile_primary_platforms_if_changed()
    assert reconciled == ["watcher", "watcher"]


def test_quick_file_sig_detects_same_size_mtime_in_place_rewrite(tmp_path):
    from gateway.run_profile_reconcile import _quick_file_sig

    config = tmp_path / "config.yaml"
    config.write_bytes(b"aaaa")
    first_stat = config.stat()
    first = _quick_file_sig(tmp_path, ("config.yaml",))
    other = tmp_path / "other"
    other.write_bytes(b"bbbb")
    while other.stat().st_ctime_ns <= first_stat.st_ctime_ns:
        os.utime(other)
    with open(other, "rb") as source, open(config, "wb") as target:
        target.write(source.read())
    os.utime(config, ns=(first_stat.st_atime_ns, first_stat.st_mtime_ns))
    assert _quick_file_sig(tmp_path, ("config.yaml",)) != first


def test_list_active_loops_strict_surfaces_read_errors(monkeypatch):
    from hermes_cli import loops

    class _Store:
        @staticmethod
        def list_prefix(_prefix):
            raise OSError("db unreadable")

    monkeypatch.setattr(loops, "_get_session_db", lambda: SimpleNamespace(state_meta=_Store()))
    assert loops.list_active_loops() == []
    with pytest.raises(OSError, match="db unreadable"):
        loops.list_active_loops(strict=True)


@pytest.mark.asyncio
async def test_handoff_empty_cache_uses_scope_profile_dir(tmp_path, monkeypatch):
    from gateway import run
    from gateway.run_adapters import GatewayAdapterLifecycleMixin

    home = tmp_path / "home"
    home.mkdir()
    (home / "state.db").write_bytes(b"db")
    polls = []

    class _Coordination:
        @staticmethod
        async def list_pending_handoffs():
            polls.append(1)
            return ()

    async def _no_sleep(_seconds):
        return None

    async def _scopes(_runner):
        return [(None, None)]

    class _Running:
        calls = 0

        def __bool__(self):
            self.calls += 1
            if self.calls == 4:
                with open(home / "state.db", "ab") as handle:
                    handle.write(b"written")
            return self.calls <= 8

    runner = SimpleNamespace(
        persistence=SimpleNamespace(
            scope=SimpleNamespace(profile_dir=home),
            aio=SimpleNamespace(coordination=_Coordination()),
        ),
        _running=_Running(),
        _process_handoff=lambda _row: None,
    )
    monkeypatch.setattr(run.asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(run, "_resolve_handoff_watch_scopes", _scopes)
    monkeypatch.setattr(run, "_reclaim_stale", lambda _runner: asyncio.sleep(0))
    monkeypatch.setattr(GatewayAdapterLifecycleMixin,
                        "_async_scope_or_null",
                        staticmethod(lambda _factory, _home: _NullAsyncScope()))

    await asyncio.wait_for(
        GatewayAdapterLifecycleMixin._handoff_watcher(runner, interval=0.0), timeout=5)
    assert len(polls) == 2


class _NullAsyncScope:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False
