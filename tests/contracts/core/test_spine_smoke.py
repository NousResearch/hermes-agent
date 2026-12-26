"""Smoke suite for the shared persistence types and backend fixture: the UTC timestamp convention, the causes, texts and reasons the errors carry, and the backend fixture's fresh state, reopen and one-store-per-profile rules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, UTC

import pytest

from persistence import (
    PERSISTENCE_ERROR_CAUSES,
    STORE_FAILURES,
    AuthorityRefusal,
    CapabilityUnsupported,
    CompressionBusy,
    CompressionClosed,
    CompressionInProgress,
    CorruptStoreError,
    DeclarativeDrift,
    DeletedWalGeneration,
    DiskFull,
    FenceStale,
    HeldRowRewritten,
    MalformedSchema,
    NotFound,
    ProfileScope,
    ProofRejected,
    PruneRowStale,
    PruneRowUnresolved,
    RetiredSessionError,
    SearchIndexCorrupt,
    SessionId,
    SessionRowMissing,
    SessionWriteGuarded,
    StaleFenceKind,
    StoreContention,
    StoreQuarantined,
    StoreReplaced,
    StoreUnavailable,
    TransientStoreError,
    TurnLeaseLost,
    UnknownExecution,
    busy_refusal,
    ensure_utc,
)

# ── Core surface: identity, records, conventions ────────────────────────────


def test_timestamp_convention_rejects_naive_and_normalizes_to_utc():
    with pytest.raises(ValueError):
        ensure_utc(datetime(2026, 9, 11, 12, 0, 0))
    offset = timezone(timedelta(hours=2))
    local = datetime(2026, 9, 11, 12, 0, 0, tzinfo=offset)
    normalized = ensure_utc(local)
    assert normalized.tzinfo == UTC
    assert normalized == local


# ── Error taxonomy ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("error, cause, builtin", [
    (SessionRowMissing(SessionId("s")), "session_row_missing", None),
    (CompressionClosed(SessionId("s"), SessionId("t")), "compression_closed", RuntimeError),
    (CompressionBusy(SessionId("s")), "compression", RuntimeError),
    (CompressionInProgress(SessionId("s")), "compression", RuntimeError),
    (TurnLeaseLost(SessionId("s")), "turn_lease", RuntimeError),
    (SessionWriteGuarded(SessionId("s")), "unknown", RuntimeError),
    (HeldRowRewritten(SessionId("s")), "unknown", RuntimeError),
    (PruneRowStale(SessionId("s")), "unknown", RuntimeError),
    (TransientStoreError(), "disk", None),
    (StoreContention(), "locked", None),
    (DiskFull(), "disk", None),
    (StoreQuarantined(), "corrupt", None),
    (MalformedSchema(), "corrupt", None),
    (SearchIndexCorrupt(), "fts_index", None),
    (DeclarativeDrift("missing column"), "unknown", RuntimeError),
    (StoreReplaced(), "replaced", RuntimeError),
    (DeletedWalGeneration(), "deleted_wal", RuntimeError),
    (AuthorityRefusal("queue_full"), "unknown", ValueError),
])
def test_every_error_names_its_cause_and_keeps_its_builtin_base(error, cause, builtin):
    assert error.cause == cause and cause in PERSISTENCE_ERROR_CAUSES
    if builtin is not None:
        assert isinstance(error, builtin)


def test_lease_and_guard_refusals_keep_the_store_texts_their_classification_reads():
    assert "turn lease" in str(TurnLeaseLost(SessionId("s"))).lower()
    assert "being compressed" in str(CompressionInProgress(SessionId("s")))
    assert "compression lease" in str(CompressionBusy(SessionId("s"))).lower()
    assert "closed by compression" in str(CompressionClosed(SessionId("s"), SessionId("t")))
    assert "turn lease" in str(SessionWriteGuarded(SessionId("s")))
    assert str(TurnLeaseLost(SessionId("s"), "custom text")) == "custom text"
    assert issubclass(CompressionInProgress, CompressionBusy) and issubclass(PruneRowStale, PruneRowUnresolved)
    assert issubclass(StoreQuarantined, CorruptStoreError) and issubclass(DeletedWalGeneration, StoreReplaced)
    assert issubclass(StoreContention, TransientStoreError) and issubclass(DiskFull, TransientStoreError)


def test_authority_refusal_has_a_bounded_one_line_detail_and_its_reason():
    refusal = AuthorityRefusal("invalid_params", field="a\nb", detail="x" * 500)
    assert (str(refusal), refusal.reason, refusal.field) == ("invalid_params", "invalid_params", "a b")
    assert len(refusal.detail) == 160
    assert AuthorityRefusal("x", field="\x00\x01").field is None
    stale = FenceStale(StaleFenceKind.STALE_GENERATION, "admission", "a1")
    assert (stale.reason, stale.kind, stale.entity, stale.entity_id) == ("stale_generation", StaleFenceKind.STALE_GENERATION, "admission", "a1")
    assert UnknownExecution("session", "s").reason == "unknown_execution"
    assert ProofRejected("worker_execution", "w").reason == "permission_denied"
    assert RetiredSessionError(SessionId("s")).reason == "session_deleted"
    assert RetiredSessionError(SessionId("s"), "not_found").reason == "not_found"
    for refusal in (stale, UnknownExecution("s", "s"), ProofRejected("s", "s"), RetiredSessionError(SessionId("s"))):
        assert isinstance(refusal, AuthorityRefusal) and isinstance(refusal, ValueError)


def test_store_failures_retry_store_errors_and_never_a_refusal():
    for failure in (StoreContention(), DiskFull(), StoreQuarantined(), StoreUnavailable(), DeletedWalGeneration()):
        assert isinstance(failure, STORE_FAILURES)
    for refusal in (AuthorityRefusal("session_busy"), TurnLeaseLost(SessionId("s")), NotFound("session", "s")):
        assert not isinstance(refusal, STORE_FAILURES)


def test_mutation_guard_refusals_map_to_session_busy_naming_a_held_compression():
    turn = busy_refusal(TurnLeaseLost(SessionId("s")))
    compressing = busy_refusal(CompressionInProgress(SessionId("s")))
    assert (turn.reason, turn.field) == ("session_busy", None)
    assert (compressing.reason, compressing.field) == ("session_busy", "compression")


# ── Fixture contract: real backend, two scopes, one provider instance ────────


def test_backend_factory_yields_fresh_state_and_tears_down(backend_factory, scope_a):
    with backend_factory() as first:
        first.open(scope_a).state_meta.set("smoke:marker", "left-over")
    with backend_factory() as second:
        assert second.open(scope_a).state_meta.get("smoke:marker") is None
    with pytest.raises(RuntimeError):
        second.open(scope_a)


@pytest.mark.design_new
def test_reopen_matches_declared_capability(backend, scope_a):
    # A backend declaring reopen_durability completes reopen() and stays usable. A non-declaring backend raises CapabilityUnsupported.
    if not backend.capabilities.reopen_durability:
        with pytest.raises(CapabilityUnsupported):
            backend.reopen()
        return
    backend.reopen()
    assert backend.capabilities.reopen_durability is True


def test_a_profile_opened_twice_is_one_store(backend, scope_a):
    # CONTRACT: a handle is bound to its profile when opened; a second open of the same profile (another label, same folder) sees the same store.
    from persistence import SessionId
    from persistence.conversation.sessions import NewSession

    created = backend.open(scope_a).sessions.create(NewSession(session_id=SessionId("eager-open"), source="cli"))
    relabelled = ProfileScope(profile_dir=scope_a.profile_dir, name="another-label")
    assert backend.open(relabelled).sessions.get(created) is not None
