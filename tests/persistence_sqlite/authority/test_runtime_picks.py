"""``SessionRuntimeRepository`` on SQLite: the epoch and the chat and deferred pick writes each open exactly one write
transaction, which a write that fails right after its first mutating statement leaves unchanged, and marking a deferred
pick asked refuses an undecodable compare value.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator

import pytest

from persistence.authority.runtime import (
    ChatPickParams,
    DeferredPick,
    chat_pick_key,
    mutation_receipt_key,
)
from tests.persistence_sqlite.authority._admission_support import BackendSeed, begin_epoch
from tests.persistence_sqlite.authority._support import (
    counted_transactions,
    dump,
    outcome,
)

PRINCIPAL = "user-1"
SID = "s-pick"
OWNER = "owner-a"


class InjectedFailure(RuntimeError):
    """Raised inside a write right after its first mutating statement."""


class _FailAfterFirstWrite:
    """A writer connection that raises right after the first INSERT, UPDATE or DELETE it runs."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def _run(self, method: str, sql: str, *args: Any) -> Any:
        result = getattr(self._conn, method)(sql, *args)
        if sql.lstrip().split(None, 1)[0].upper() in {"INSERT", "UPDATE", "DELETE"}:
            raise InjectedFailure(sql)
        return result

    def execute(self, sql: str, *args: Any) -> Any:
        return self._run("execute", sql, *args)

    def executemany(self, sql: str, *args: Any) -> Any:
        return self._run("executemany", sql, *args)


@contextmanager
def failing_after_first_write(holder: Any) -> Iterator[None]:
    """Every write transaction on ``holder`` fails right after its first mutating statement."""
    write = holder._execute_write

    def failing(fn: Callable[[Any], Any], *args: Any, **kwargs: Any) -> Any:
        return write(lambda conn: fn(_FailAfterFirstWrite(conn)), *args, **kwargs)

    holder._execute_write = failing
    try:
        yield
    finally:
        del holder._execute_write


def assert_one_write(store: Any, call: Callable[[], Any]) -> None:
    """``call`` is one write transaction: a failure after its first mutating statement leaves every table as it
    was, and the call itself opens exactly one write and no read."""
    holder = store.holder()
    before = dump(store.store_path)
    with failing_after_first_write(holder), pytest.raises(InjectedFailure):
        call()
    assert dump(store.store_path) == before
    with counted_transactions(holder) as counts:
        assert outcome(call)[0] == "ok"
    assert counts == {"write": 1, "read": 0}


def build_seed(store: Any, seed: Callable[[Any], Any]) -> None:
    """Run ``seed(db)`` for ``store`` with a :class:`BackendSeed`."""
    seed(BackendSeed(store))


def _seed(store: Any) -> None:
    def seed(db: Any) -> None:
        db.create_session(SID, source="telegram")
        begin_epoch(db, OWNER)
    build_seed(store, seed)


def _chat_params(request_id: str = "req-chat", *, model: str = "m-2", revision: int = 0, generation: int = 0) -> ChatPickParams:
    return ChatPickParams(request_id=request_id, operation="model", payload={"model": model},
                          expected_revision=revision, expected_generation=generation)


# ── begin_epoch ───────────────────────────────────────────────────────────────


def test_begin_epoch_is_one_write(store):
    _seed(store)
    assert_one_write(store, lambda: store.runtime.begin_epoch(instance_id="owner-b"))


# ── chat picks ────────────────────────────────────────────────────────────────


def test_commit_chat_pick_is_one_write(store):
    _seed(store)
    params = _chat_params()
    key, digest = chat_pick_key(PRINCIPAL, SID, params)
    assert_one_write(store, lambda: store.runtime.commit_chat_pick(
        1, key=key, digest=digest, session_id=SID, params=params, result={"session_id": SID, "model": "m-2"}))


# ── deferred picks ────────────────────────────────────────────────────────────


def _defer_args(operation: str, payload: dict[str, Any], request_id: str) -> tuple[str, str]:
    return mutation_receipt_key(PRINCIPAL, SID, request_id, operation=operation, payload=payload,
                                expected_revision=0, expected_generation=0)


def test_defer_model_pick_is_one_write(store):
    _seed(store)
    key, digest = _defer_args("model", {"model": "m-2"}, "r1")
    assert_one_write(store, lambda: store.runtime.defer_model_pick(1, key=key, digest=digest, session_id=SID, pick=DeferredPick(
        operation="model", principal_id=PRINCIPAL, request_id="r1", payload={"model": "m-2"})))


def _seed_deferred(store: Any) -> str:
    """Seed a deferred model pick through the verb and return the stored slot value."""
    _seed(store)
    key, digest = _defer_args("model", {"model": "m-2"}, "r1")
    store.runtime.defer_model_pick(1, key=key, digest=digest, session_id=SID, pick=DeferredPick(
        operation="model", principal_id=PRINCIPAL, request_id="r1", payload={"model": "m-2"}))
    return store.runtime.deferred_pick(SID).stored


def test_forget_deferred_pick_is_one_write(store):
    stored = _seed_deferred(store)
    assert_one_write(store, lambda: store.runtime.forget_deferred_pick(SID, stored=stored))


def test_mark_deferred_pick_asked_refuses_an_undecodable_compare_value(store):
    from persistence import AuthorityRefusal

    _seed(store)
    with pytest.raises(AuthorityRefusal) as caught:
        store.runtime.mark_deferred_pick_asked(SID, stored="not json", confirm="tok-1")
    assert caught.value.reason == "invalid_params"


def test_mark_deferred_pick_asked_is_one_write(store):
    stored = _seed_deferred(store)
    assert_one_write(store, lambda: store.runtime.mark_deferred_pick_asked(SID, stored=stored, confirm="tok-1"))


# ── commit_refreshed_policy / local_snapshot ──────────────────────────────────


def _seed_local_binding(store: Any) -> tuple[str, dict[str, Any]]:
    from gateway.session_policy import created_surface
    from persistence.authority.bindings import NewSessionBinding, local_session_id
    from persistence.core.identity import SessionId

    sid = str(local_session_id("default", PRINCIPAL, "req-refresh"))
    route = f"agent:main:local:dm:{sid}"
    stamp = "2026-09-16T10:00:00+00:00"
    policy: dict[str, Any] = {
        "source": "cli",
        "model": "model-a",
        "cwd": "/workspace",
        "request_json": '{"kind":"launch","n":1}',
    }
    binding = NewSessionBinding(
        profile_id="default",
        principal_id=PRINCIPAL,
        request_id="req-refresh",
        session_id=SessionId(sid),
        route=route,
        entry={
            "session_key": route,
            "session_id": sid,
            "created_at": stamp,
            "updated_at": stamp,
            "origin": {
                "chat_id": sid,
                "chat_type": "dm",
                "user_id": PRINCIPAL,
                "platform": "local",
            },
        },
        policy=policy,
        created_source=created_surface("cli") or "cli",
    )

    def seed(db: Any) -> None:
        begin_epoch(db, OWNER)
        db.store.bindings.reserve(epoch=1, binding=binding, owner=None)

    build_seed(store, seed)
    return sid, policy


def test_commit_refreshed_policy_valid_receipt_bumps_generation(store):
    sid, old = _seed_local_binding(store)
    generation = store.runtime.commit_refreshed_policy(
        1,
        session_id=sid,
        old=old,
        new={**old, "model": "model-b"},
        generation=0,
    )
    assert generation == 1


@pytest.mark.parametrize("raw", ["{bad", "[]", "123", '"s"', "null", None])
def test_commit_refreshed_policy_refuses_corrupt_local_receipt(store, raw):
    from persistence.core.errors import AuthorityRefusal
    from persistence.sqlite.conversation._store.local import POLICY_PREFIX

    sid, old = _seed_local_binding(store)
    store.holder()._execute_write(
        lambda c: c.execute(
            "UPDATE state_meta SET value=? WHERE key=?",
            (raw, POLICY_PREFIX + sid),
        )
    )
    with pytest.raises(AuthorityRefusal) as caught:
        store.runtime.commit_refreshed_policy(
            1,
            session_id=sid,
            old=old,
            new={**old, "model": "model-b"},
            generation=0,
        )
    assert caught.value.reason == "storage_unavailable"


def test_commit_refreshed_policy_refuses_missing_local_receipt(store):
    from persistence.core.errors import AuthorityRefusal
    from persistence.sqlite.conversation._store.local import POLICY_PREFIX

    sid, old = _seed_local_binding(store)
    store.holder()._execute_write(
        lambda c: c.execute(
            "DELETE FROM state_meta WHERE key=?",
            (POLICY_PREFIX + sid,),
        )
    )
    with pytest.raises(AuthorityRefusal) as caught:
        store.runtime.commit_refreshed_policy(
            1,
            session_id=sid,
            old=old,
            new={**old, "model": "model-b"},
            generation=0,
        )
    assert caught.value.reason == "runtime_coordination_required"
