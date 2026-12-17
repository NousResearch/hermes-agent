"""Integration tests for offline DM queue (Part 2) and the §3 error-name split (Part 3).

Covers PR #162008:

- Part 2: DMs to idle seats (``session_id == ''``) are queued, not raised.
- Part 3: error names split idle (``no_live_target``, retryable) from
  changed-payload rewrites (``admission_conflict``, not retryable).

House rules (``tests/AGENTS.md``): these tests are all **behavioral** — they
drive the code path rather than reading source text (the old ``verify_*``
functions read a ``.py`` file and asserted on its text, which is banned and was
never collected by pytest). No hard-coded home paths: every path is anchored on
``Path(__file__)`` or a pytest ``tmp_path``, and nothing writes to ``~/.hermes/``.
"""
from pathlib import Path

import pytest

# Repository root: this file lives at <root>/tests/test_admission_queue_integration.py.
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_modules_import():
    """The PR's touched modules import cleanly (behavioral, not a py_compile smoke test)."""
    import gateway.session_bot_mailbox  # noqa: F401
    import persistence.sqlite.authority._admission_store  # noqa: F401
    import tools.bot_mode_dm  # noqa: F401


def _idle_receipt(delivery_id: str, home: Path) -> dict:
    """A receipt record for an idle seat (``session_id == ''``)."""
    return {
        "delivery_id": delivery_id,
        "profile_home": str(home),
        "session_id": "",
        "principal_id": "principal-1",
        "message": "hello",
        "author": {"id": "sender-1"},
        "status": "queued",
        "notification_category": "result",
    }


def test_receipt_identical_retry_is_idempotent(tmp_path):
    """§3 regression: an identical retry of an empty-session receipt is a no-op, never a refusal.

    Before the fix, ``_write_receipt`` classified any empty-session retry as
    ``no_live_target`` (raised) *before* the field comparison ran, so an
    identical delivery retry raised instead of being accepted idempotently.
    After the fix, an identical record merges and is accepted.
    """
    from gateway import session_bot_mailbox as m

    home = tmp_path / "home"
    record = _idle_receipt("dm-idempotent", home)

    assert m._write_receipt(home, record) is True, "first write must be accepted"

    # Identical retry: no raise, no-op accept (idempotency preserved).
    assert m._write_receipt(home, record) is True, (
        "identical retry must stay idempotent, not raise no_live_target"
    )

    # The receipt on disk is the merged record, unchanged by the identical retry.
    from tools import bot_live_delivery as bld
    with bld._locked(home) as root:
        stored = bld._read(root / "dm-idempotent.json")
    assert stored is not None
    assert stored["session_id"] == ""
    assert stored["principal_id"] == "principal-1"
    assert stored["message"] == "hello"


def test_receipt_changed_payload_admission_conflict(tmp_path):
    """§3: a changed-payload rewrite of a receipt is an ``admission_conflict``.

    The reviewer's classification: ``admission_conflict`` is reserved for
    receipt rewrites; ``no_live_target`` belongs on the admission path only.
    A genuine change to an already-admitted empty-session receipt must surface
    as ``admission_conflict`` (not the idle ``no_live_target``), per the PR's own
    docs (website/docs/developer-guide/desktop-idle-dm-admission.md).
    """
    from gateway import session_bot_mailbox as m
    from persistence.core.errors import AuthorityRefusal

    home = tmp_path / "home"
    original = _idle_receipt("dm-conflict", home)
    assert m._write_receipt(home, original) is True

    changed = dict(original, message="a different payload")
    with pytest.raises(AuthorityRefusal) as exc:
        m._write_receipt(home, changed)
    assert exc.value.reason == "admission_conflict"


def test_admission_store_accepts_queue_intent(tmp_path):
    """Part 2: ``admit_session_input`` accepts ``intent='queue'`` and records it queued.

    Behavioral (calls the store, asserts the resulting row), replacing the old
    source-text ``verify_admission_store_signature``.
    """
    from persistence.sqlite import SQLiteBackend
    from persistence_assembly import profile_scope
    from persistence.sqlite.authority._admission_store import admit_session_input
    from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
    from persistence.sqlite.conversation._store.sessions import create_session

    scope = profile_scope(home=tmp_path / "p")
    (tmp_path / "p").mkdir(parents=True, exist_ok=True)
    backend = SQLiteBackend({scope.hermes_home_key: tmp_path / "p" / "state.db"})
    try:
        holder = backend.open(scope).holder()
        create_session(holder, "root", "cli", system_prompt="PREFIX")
        epoch = begin_runtime_epoch(holder, instance_id="owner")
        row, created = admit_session_input(
            holder, epoch=epoch, principal_id="human", session_id="root",
            request_id="original", payload={"text": "FIRST"}, intent="queue",
        )
        assert created is True
        assert row["status"] == "queued"
        assert row["intent"] == "queue"
    finally:
        backend.close()


def test_idle_seat_admission_classifies_no_live_target(tmp_path, monkeypatch):
    """Part 2 + Part 3 (admission path): a DM to an idle seat is QUEUED and carries
    ``no_live_target`` (the retryable idle code), not ``admission_conflict``.

    Behavioral replacement for ``verify_idle_seat_code_path`` and the
    "no-live-owner admission → no_live_target" regression the reviewer asked for.
    """
    from types import SimpleNamespace

    import hermes_cli.gateway_runtime as runtime
    import persistence.sqlite.authority._admission_store as store_mod
    import tools.bot_mode_dm as bot_mode_dm
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    from tools.bot_failure_reasons import NO_LIVE_TARGET, AUTO_RETRYABLE

    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "scratch", "cli", title="Scratch")
    db.close()

    monkeypatch.setattr(
        runtime, "discover_gateway_endpoint",
        lambda home, timeout: SimpleNamespace(
            state="ready", endpoint=SimpleNamespace(instance_id="authority-idle")))

    calls = []

    def fake_admit(holder, **kw):
        calls.append({"holder": holder, **kw})
        return ({"status": "queued", "intent": kw["intent"],
                 "request_id": kw["request_id"], "principal_id": kw["principal_id"],
                 "session_id": kw["session_id"]}, True)

    monkeypatch.setattr(store_mod, "admit_session_input", fake_admit)

    dm = tmp_path / "dm_idle.txt"
    dm.write_text("hello idle seat", encoding="utf-8")

    record = bot_mode_dm._admit_live_dm(tmp_path, str(dm), {"id": "sender-42"})

    assert len(calls) == 1, f"idle branch did not reach admit_session_input (calls={len(calls)})"
    call = calls[0]
    assert call["intent"] == "queue", f"expected intent='queue', got {call['intent']!r}"
    assert call["payload"].get("error") == NO_LIVE_TARGET, (
        f"idle queue payload should be no_live_target, got {call['payload']!r}")
    # no_live_target is retryable; admission_conflict is not — the split is load-bearing.
    assert NO_LIVE_TARGET in AUTO_RETRYABLE
    assert record.get("status") == "queued"
    assert record.get("intent") == "queue"


def test_idle_dm_branch_executes_and_queues(tmp_path, monkeypatch):
    """Regression: the idle branch reaches ``admit_session_input`` via a real
    ``_open_holder()`` call (NameError no longer kills it) and the DM is queued.

    Before the fix, the idle branch used ``_open_holder()`` but it was never
    defined, so reaching it raised ``NameError: name '_open_holder' is not
    defined`` and the DM was never queued.
    """
    from types import SimpleNamespace

    import hermes_cli.gateway_runtime as runtime
    import persistence.sqlite.authority._admission_store as store_mod
    import tools.bot_mode_dm as bot_mode_dm
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "scratch", "cli", title="Scratch")
    db.close()

    monkeypatch.setattr(
        runtime, "discover_gateway_endpoint",
        lambda home, timeout: SimpleNamespace(
            state="ready", endpoint=SimpleNamespace(instance_id="authority-idle")))

    calls = []

    def fake_admit(holder, **kw):
        calls.append({"holder": holder, **kw})
        return ({"status": "queued", "intent": kw["intent"],
                 "request_id": kw["request_id"], "principal_id": kw["principal_id"],
                 "session_id": kw["session_id"]}, True)

    monkeypatch.setattr(store_mod, "admit_session_input", fake_admit)

    dm = tmp_path / "dm_idle.txt"
    dm.write_text("hello idle seat", encoding="utf-8")

    record = bot_mode_dm._admit_live_dm(tmp_path, str(dm), {"id": "sender-42"})

    assert len(calls) == 1, (
        f"idle branch did not reach admit_session_input — NameError on _open_holder? "
        f"(calls={len(calls)})")
    call = calls[0]
    assert call["intent"] == "queue", f"expected intent='queue', got {call['intent']!r}"
    assert call["payload"].get("error") == "no_live_target", (
        f"expected error='no_live_target', got {call['payload']!r}")
    # The holder is a real StoreHolder bound to the live state.db (not a stub),
    # proving _open_holder() returns a working store and the branch executes.
    assert type(call["holder"]).__name__ == "StoreHolder", (
        f"holder should be a real StoreHolder, got {type(call['holder']).__name__}")
    assert call["holder"].db_path is not None, "StoreHolder must be bound to a live state.db path"
    assert record.get("status") == "queued"
    assert record.get("intent") == "queue"
    assert record.get("request_id"), "queued record must carry its request_id"
