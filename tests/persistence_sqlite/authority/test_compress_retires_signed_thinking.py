"""The ``session.mutate compress`` receipt retires the kept rows' signed thinking in its own transaction (#139791).

Desktop, the TUI and mobile compress through ``session.mutate``, which summarizes outside the agent's
``compress_context`` and publishes the prepared transcript through ``SessionRuntimeRepository.mutate``. The prepared
``retired_thinking`` fingerprints join the session's stored rejected-thinking set in the same write as the archive:
never replacing what a 400 recovery stored, never written by a refused commit, and an exact retry replays the
receipt without a second write. A fresh profile per generated example, through the store's public runtime API;
nothing is replaced.
"""

from __future__ import annotations

import contextlib
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

import pytest
from hypothesis import example, given, settings, strategies as st

from persistence.authority.runtime import LocalSnapshot, PreparedMutation, parse_mutation
from persistence.core.errors import AuthorityRefusal
from persistence.workers.vocabulary import ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY as KEY
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages

_SETTINGS = settings(max_examples=10, deadline=None)
_FINGERPRINTS = st.lists(st.integers(0, 40).map(lambda n: f"{n:064x}"), max_size=8, unique=True)
_KEPT = [{"role": "user", "content": "[CONTEXT COMPACTION] summary", "_compressed_summary": True},
         {"role": "assistant", "content": "kept reply"}]


@contextlib.contextmanager
def _session() -> Iterator[tuple[Any, int, str]]:
    """A fresh profile per generated example (no example sees another's rows) holding one local session."""
    from gateway.config import Platform
    from gateway.session import SessionEntry, SessionSource
    from gateway.session_lifecycle import _now
    from gateway.session_local import commit_local_session
    from gateway.session_policy import build_policy
    from persistence.authority.bindings import local_session_id

    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        mp.setenv("HERMES_HOME", tmp)
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            epoch = store.runtime.begin_epoch(instance_id="owner")
            sid = local_session_id("profile", "human", "r")
            source = SessionSource(platform=Platform.LOCAL, chat_id=sid, user_id="human", chat_type="dm")
            now = _now()
            entry = SessionEntry("local:" + sid, sid, now, now, origin=source, platform=Platform.LOCAL)
            policy = build_policy({"source": "cli", "cwd": tmp, "model": "m", "toolsets": []},
                                  {"platform_toolsets": {"cli": []}}, private_secrets={})
            commit_local_session(store, epoch=epoch, receipt={
                "profile_id": "profile", "principal_id": "human", "request_id": "r", "session_id": sid,
                "route": entry.session_key, "entry": entry.to_dict(), "policy": asdict(policy)})
            yield store, epoch, sid
        finally:
            store.close()


def _fields(store: Any, sid: str, request_id: str) -> dict[str, Any]:
    row = store.sessions.get(sid)
    return dict(principal_id="human", session_id=sid, request_id=request_id, expected_revision=row.runtime_revision,
                expected_generation=row.runtime_generation, command=parse_mutation("compress", {}))


def _prepare(store: Any, epoch: int, sid: str) -> LocalSnapshot:
    snapshot = store.runtime.prepare_mutation(epoch, **_fields(store, sid, "prepare"))
    assert isinstance(snapshot, LocalSnapshot)
    return snapshot


def _commit(store: Any, epoch: int, fields: dict[str, Any], snapshot: LocalSnapshot, retired: list[str]) -> Any:
    from gateway.session_persistence import owner_rule

    return store.runtime.mutate(epoch, **fields, owner=owner_rule(), prepared=PreparedMutation(
        snapshot, {"messages": list(_KEPT), "retired_thinking": retired}))


@_SETTINGS
@given(prior=st.one_of(st.none(), _FINGERPRINTS), retired=_FINGERPRINTS)
@example(prior=[f"{1:064x}", f"{2:064x}"], retired=[f"{2:064x}", f"{3:064x}"])  # overlapping, both non-empty
@example(prior=None, retired=[])
def test_compress_receipt_adds_retired_thinking_to_the_stored_set(prior: list[str] | None, retired: list[str]) -> None:
    """After the commit the stored set is exactly what a 400 recovery stored plus what the compaction retired;
    a compaction that retires nothing leaves the key as it was. An exact retry writes nothing."""
    with _session() as (store, epoch, sid):
        target = _prepare(store, epoch, sid).target
        seed_messages(store, target, *({"role": r, "content": f"old {i}"} for i in range(4) for r in ("user", "assistant")))
        if prior is not None:
            store.sessions.patch_model_config(target, {KEY: prior})
        fields = _fields(store, sid, "compress")
        snapshot = _prepare(store, epoch, sid)

        outcome = _commit(store, epoch, fields, snapshot, retired)

        assert not outcome.replayed and outcome.result["target_session_id"] == target
        stored = store.sessions.get_model_config_value(target, KEY, None)
        assert stored == (sorted({*(prior or ()), *retired}) if retired else prior)
        retry = _commit(store, epoch, fields, snapshot, retired)
        assert retry.replayed and retry.result == outcome.result
        assert store.sessions.get_model_config_value(target, KEY, None) == stored


@_SETTINGS
@given(retired=_FINGERPRINTS.filter(bool))
def test_a_refused_compress_retires_nothing(retired: list[str]) -> None:
    """A commit fenced by a revision another mutation has moved past is refused and publishes nothing."""
    from gateway.session_persistence import owner_rule

    with _session() as (store, epoch, sid):
        snapshot = _prepare(store, epoch, sid)
        fields = _fields(store, sid, "compress")
        rename = dict(_fields(store, sid, "rename"), command=parse_mutation("rename", {"title": "Renamed"}))
        assert not store.runtime.mutate(epoch, **rename, owner=owner_rule()).replayed

        with pytest.raises(AuthorityRefusal):
            _commit(store, epoch, fields, snapshot, retired)
        assert store.sessions.get_model_config_value(snapshot.target, KEY, None) is None
