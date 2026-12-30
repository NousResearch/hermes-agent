"""The owner-run filtered prune (``session.prune``) retires every committed id from the owner's memory
even when the post-delete cleanup raises, and still runs that cleanup when nothing was deleted."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from persistence.housekeeping.maintenance import PruneResult


class _Maintenance:
    def __init__(self, outcome=None, error=None):
        self._outcome, self._error = outcome, error

    def prune_sessions(self, **_kwargs):
        if self._error is not None:
            raise self._error
        return self._outcome


def _owner(monkeypatch, maintenance, cleanup_error=None):
    import gateway.session_ingress_media as media
    import gateway.session_mutations as mutations
    import session_retention

    calls = SimpleNamespace(cleanup=[], retired=[])

    def cleanup(_store, _home, ids, **_kwargs):
        calls.cleanup.append(list(ids))
        if cleanup_error is not None:
            raise cleanup_error

    monkeypatch.setattr(session_retention, "after_sessions_removed", cleanup)
    monkeypatch.setattr(mutations, "retire_live_sessions", lambda _authority, ids: calls.retired.append(list(ids)))
    monkeypatch.setattr(media, "native_inputs_root", lambda: "/media")
    store = SimpleNamespace(maintenance=maintenance, scope=SimpleNamespace(profile_dir="/profile"))
    return SimpleNamespace(persistence=store), calls


@pytest.mark.asyncio
async def test_cleanup_error_after_a_clean_prune_still_retires_the_deleted_ids(monkeypatch):
    from gateway.session_prune import _apply
    authority, calls = _owner(monkeypatch, _Maintenance(PruneResult(count=2, deleted_ids=("a", "b"))),
                              cleanup_error=RuntimeError("media collection failed"))
    with pytest.raises(RuntimeError, match="media collection failed"):
        await _apply(authority, {"older_than_days": 30}, None)
    assert calls.cleanup == [["a", "b"]]
    assert calls.retired == [["a", "b"]]


@pytest.mark.asyncio
async def test_cleanup_error_after_a_partial_prune_still_retires_the_committed_ids(monkeypatch):
    from gateway.session_prune import _apply
    partial = RuntimeError("database is locked")
    partial.committed_ids = ("a",)
    authority, calls = _owner(monkeypatch, _Maintenance(error=partial),
                              cleanup_error=RuntimeError("media collection failed"))
    with pytest.raises(RuntimeError, match="media collection failed"):
        await _apply(authority, {"older_than_days": 30}, None)
    assert calls.cleanup == [["a"]]
    assert calls.retired == [["a"]]


@pytest.mark.asyncio
async def test_a_prune_that_deleted_nothing_still_collects_retired_media(monkeypatch):
    """``after_sessions_removed`` collects retired media even with no removed ids (its docstring),
    as every other prune caller (CLI, dashboard, auto-maintenance) runs it."""
    from gateway.session_prune import _apply
    authority, calls = _owner(monkeypatch, _Maintenance(PruneResult(count=0, deleted_ids=())))
    assert await _apply(authority, {"older_than_days": 30}, None) == {"deleted": 0}
    assert calls.cleanup == [[]]


def _operator_connection():
    authority = SimpleNamespace(profile_id="p")
    actor = SimpleNamespace(profile_id="p", capabilities={"session:operator"})
    return SimpleNamespace(authority=authority, actor=actor, native_owner=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [
    {"never_active_source": "kanban"},                          # a source with no never-active mode
    {"never_active_days": 30, "never_active_source": ""},       # empty source
    {"never_active_days": 30, "never_active_source": 7},        # non-string source
])
async def test_never_active_source_is_refused_unless_it_narrows_a_never_active_prune(params):
    from gateway.session_prune import prune
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal) as refused:
        await prune(_operator_connection(), None, params)
    assert refused.value.reason == "invalid_params"
