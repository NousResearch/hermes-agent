"""A branch of a session starts with the signed thinking its parent already retired or had refused (#139791).

A committed compaction retires every signed block its kept rows carry, and a signature 400 refuses the blocks of
the rejected request; both write one per-session fingerprint set (``agent/anthropic_thinking_replay.py``). A branch
copies the parent's transcript, so unless it starts with that set its first native request replays every retired
signature and draws the same 400 and retry. Every branch writer creates the child row through one of two store
paths, and the parent's set rides into the child in the transaction that creates it:

* ``sessions.create`` with the branch marker: the gateway's ``/branch`` and the REST fork (``NewSession`` with
  ``SessionLineageKind.BRANCH``) and the CLI's ``/branch`` (``SessionDB.create_session`` with ``_branched_from``);
* the canonical ``session.mutate branch`` receipt (Desktop / TUI), which also stamps ``_fork_after_row_id``.

Reset and delegate children copy no transcript and start with none. A routed background-review fork (another
Claude model) replays the parent's rows with no store of its own and inherits the set too.

Zero mocks: real SQLite stores, the real store writers, a real ``AIAgent`` and its real ``_compress_context``
commit, the real owner's ``session.mutate`` RPC, production request assembly and the native converter. Only the
summary model call is replaced (the external LLM boundary); nothing is sent.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import itertools
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
from hypothesis import HealthCheck, Phase, given, settings, strategies as st

from agent.anthropic_thinking_replay import rejected_thinking_fingerprints as _stored_set
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.workers.vocabulary import ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY as KEY
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.signed_thinking import (
    ANTHROPIC, MODEL, SETTINGS, blocks, committed, compact, example, history, kept_opaques, real_agent, turns,
    wire_opaques)
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle  # autouse closer

_STORE_SETTINGS = settings(max_examples=25, deadline=None,
                           suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
# Real agents per example: a failing draw is already small and printed, so it is reported as drawn, not shrunk.
_AGENT_SETTINGS = settings(SETTINGS, phases=(Phase.explicit, Phase.reuse, Phase.generate))
_IDS = itertools.count()

# A fingerprint as the store holds it (sha256 hex). Integers, not ``st.text``: see ``tests/fixtures/signed_thinking``.
fingerprints = st.sets(st.integers(0, 10**9).map(lambda n: hashlib.sha256(str(n).encode()).hexdigest()), max_size=12)


@contextlib.contextmanager
def _store() -> Iterator[Any]:
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        mp.setenv("HERMES_HOME", tmp)
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            yield store
        finally:
            store.close()


def rejected_thinking_fingerprints(store: Any, session_id: str) -> set[str]:
    """The set an agent on ``session_id`` restores (the agent's own reader, over the writer handle)."""
    return _stored_set(store, session_id, persistence=store)


def _parent(store: Any, retired: set[str]) -> str:
    sid = f"parent-{next(_IDS)}"
    seed_session(store, sid, "cli", model=MODEL)
    seed_messages(store, sid, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"})
    if retired:
        store.sessions.patch_model_config(sid, {KEY: sorted(retired)})  # the store ``_persist`` writes
    return sid


# The writers that create a child row through ``sessions.create``, and whether each child is a branch.
_CREATE_WRITERS = {
    # gateway ``/branch`` and ``POST /api/sessions/{id}/fork``
    "lineage_branch": (lambda parent: {"lineage_kind": SessionLineageKind.BRANCH}, True),
    # CLI ``/branch``: its own model_config with the marker
    "marker_branch": (lambda parent: {"model_config": {"max_iterations": 9, "_branched_from": parent}}, True),
    "reset": (lambda parent: {"lineage_kind": SessionLineageKind.RESET}, False),
    "delegate": (lambda parent: {"lineage_kind": SessionLineageKind.DELEGATE}, False),
    "plain_child": (lambda parent: {}, False),
}


@_STORE_SETTINGS
@given(retired=fingerprints, writer=st.sampled_from(sorted(_CREATE_WRITERS)), learned=fingerprints)
def test_a_branch_created_through_the_store_starts_with_the_parents_set(retired, writer, learned):
    """The child holds exactly the parent's set when it is a branch, none otherwise; the child's own later
    learning never reaches the parent (a copy, not a share)."""
    fields, is_branch = _CREATE_WRITERS[writer]
    with _store() as store:
        parent = _parent(store, retired)
        child = f"child-{next(_IDS)}"
        store.sessions.create(NewSession(session_id=child, source="cli", parent_session_id=parent, **fields(parent)))

        assert rejected_thinking_fingerprints(store, child) == (retired if is_branch else set())
        if writer == "marker_branch":  # the writer's own keys stand beside the inherited set
            assert store.sessions.get_model_config_value(child, "max_iterations") == 9

        store.sessions.patch_model_config(child, {KEY: sorted(rejected_thinking_fingerprints(store, child) | learned)})
        assert rejected_thinking_fingerprints(store, parent) == retired


@_STORE_SETTINGS
@given(retired=fingerprints)
def test_the_cli_session_db_branch_writer_inherits_too(retired):
    """``hermes_state.SessionDB.create_session`` (the classic CLI's ``/branch``) forwards to the same store write."""
    from hermes_state import SessionDB

    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        mp.setenv("HERMES_HOME", tmp)
        store, db = open_persistence(profile_scope(home=Path(tmp))), SessionDB(Path(tmp) / "state.db")
        try:
            parent = _parent(store, retired)
            db.create_session(session_id="cli-branch", source="cli", model=MODEL, parent_session_id=parent,
                              model_config={"max_iterations": 9, "reasoning_config": None, "_branched_from": parent})
            assert rejected_thinking_fingerprints(store, "cli-branch") == retired
        finally:
            db.close()
            store.close()


@_AGENT_SETTINGS
@given(data=st.data(), before=st.integers(8, 12), after=st.integers(1, 3))
def test_a_fresh_agent_on_a_branch_of_a_compacted_session_replays_only_post_boundary_blocks(data, before, after):
    """End to end: a real compaction retires the kept rows' blocks; a gateway-style branch (child row, then the
    copied history) opened by a fresh agent sends only the blocks produced after the boundary."""
    old, new = data.draw(blocks("old", before)), data.draw(blocks("new", after))
    with example() as (agent, store):
        compressed = compact(agent, history(old))
        assert committed(agent) and kept_opaques(compressed)

        store.sessions.create(NewSession(session_id="branch", source="cli", model=MODEL, parent_session_id="s1",
                                         lineage_kind=SessionLineageKind.BRANCH))
        store.messages.append_batch("branch", [NewMessage.from_live(row) for row in compressed if row["role"] != "system"])
        branched = real_agent(store, "branch")
        assert wire_opaques(branched, [*compressed, *turns(new, start=100)]) == [opaque for _, opaque in new]


# -- the canonical ``session.mutate branch`` receipt --------------------------------------------------------------


@contextlib.contextmanager
def _owner(home: Path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import SessionAuthority
    from gateway.session_controls import AuthorityConnection

    monkeypatch.setattr(run, "_load_gateway_config", dict)
    store = SessionStore(home / "sessions", GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id="owned", instance_id="owner",
                                 persistence=storage_handle(db.scope.profile_dir),
                                 epoch=db.runtime.begin_epoch(instance_id="owner"))
    connection = AuthorityConnection(authority, object(), {"user_id": "human"})
    loop = asyncio.new_event_loop()
    try:
        yield loop, authority, db, connection
    finally:
        loop.run_until_complete(connection.close())
        loop.close()
        store.close_all_db_handles()


async def _mutate_branch(connection, db, sid):
    session = session_row(db, sid)
    reply = await connection.dispatch({"id": 1, "method": "session.mutate", "params": {
        "session_id": sid, "request_id": f"branch-{next(_IDS)}", "expected_revision": session["runtime_revision"],
        "expected_generation": session["runtime_generation"], "operation": "branch", "payload": {}}})
    assert "result" in reply, reply
    return reply["result"]["branched_session_id"]


def test_the_canonical_branch_receipt_starts_the_child_with_the_parents_set(tmp_path, monkeypatch):
    from gateway.session_local import create_local_session

    with _owner(tmp_path, monkeypatch) as (loop, authority, db, connection):
        @_STORE_SETTINGS
        @given(retired=fingerprints, rows=st.integers(1, 4))
        def check(retired, rows):
            ref = create_local_session(authority, connection.actor, dict(
                request_id=f"owner-{next(_IDS)}", source="cli", cwd=str(tmp_path), model="m", toolsets=[]))
            sid = ref.session_id
            for i in range(rows):
                seed_messages(db, sid, {"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"})
            if retired:
                db.sessions.patch_model_config(sid, {KEY: sorted(retired)})
            parent_tip = db.lineage.tip(sid)
            child = loop.run_until_complete(_mutate_branch(connection, db, sid))

            assert rejected_thinking_fingerprints(db, child) == rejected_thinking_fingerprints(db, parent_tip) == retired
            # The receipt's own markers stand beside the inherited set.
            assert db.sessions.get_model_config_value(child, "_branched_from") == parent_tip
            assert db.sessions.get_model_config_value(child, "_fork_after_row_id") == \
                db.messages.active_watermark(child).last_active

        check()


# -- a routed review fork ------------------------------------------------------------------------------------------


@_AGENT_SETTINGS
@given(data=st.data(), before=st.integers(8, 12), after=st.integers(1, 3))
def test_a_review_routed_to_another_claude_model_replays_only_post_boundary_blocks(data, before, after):
    """A review routed to another Claude model keeps the parent's recent signed rows but has no store to read the
    retired set from: it starts with the parent's, so its request replays only the blocks after the boundary."""
    from agent.background_review import build_cache_parity_fork

    old, new = data.draw(blocks("old", before)), data.draw(blocks("new", after))
    with example() as (agent, _store):
        compressed = compact(agent, history(old))
        assert committed(agent) and kept_opaques(compressed)

        routed_to = {"provider": "anthropic", "model": "claude-opus-5-5", "base_url": ANTHROPIC,
                     "api_key": "sk-ant...back"}
        fork, _runtime, routed = build_cache_parity_fork(agent, routed_to, max_iterations=2)
        try:
            assert routed and fork.model == "claude-opus-5-5" and fork._session_db is None
            assert wire_opaques(fork, [*compressed, *turns(new, start=100)]) == [opaque for _, opaque in new]
        finally:
            fork.close()
