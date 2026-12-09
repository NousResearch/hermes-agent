from datetime import UTC, datetime

import pytest

from hermes_cli.read_gate import (
    GateRecord,
    ReadGateStopped,
    Unverified,
    Verified,
    run_verified,
)


def test_matching_source_returns_verified_with_provenance():
    checked_at = datetime(2026, 12, 9, tzinfo=UTC)
    record = GateRecord({"status": "ready"}, "sqlite:kanban.db/tasks", checked_at)

    result = record.verify(lambda: {"status": "ready"})

    assert isinstance(result, Verified)
    assert result.value == {"status": "ready"}
    assert result.record.source == "sqlite:kanban.db/tasks"
    assert result.record.checked_at == checked_at
    assert result.verified_at.tzinfo is not None


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (GateRecord("ready", None, datetime.now(UTC)), "traceable source"),
        (GateRecord("ready", "sqlite:tasks", None), "last-check time"),
    ],
)
def test_missing_provenance_is_an_unverified_stop_without_fetch(record, reason):
    fetched = False

    def fetch():
        nonlocal fetched
        fetched = True
        return "ready"

    result = record.verify(fetch)

    assert isinstance(result, Unverified)
    assert result.decision == "stop"
    assert reason in result.reason
    assert "system of record" in result.recovery
    assert fetched is False


def test_changed_source_stops_and_never_runs_action():
    writes = []
    record = GateRecord(2, "file:counter.json", datetime.now(UTC))

    with pytest.raises(ReadGateStopped, match="Unverified claim") as stopped:
        run_verified(record, lambda: 3, writes.append)

    assert stopped.value.result.decision == "stop"
    assert writes == []


def test_unreadable_source_stops_and_never_runs_action():
    writes = []
    record = GateRecord("ready", "api:/tasks/1", datetime.now(UTC))

    def unavailable():
        raise OSError("offline")

    with pytest.raises(ReadGateStopped) as stopped:
        run_verified(record, unavailable, writes.append)

    assert "could not be read" in stopped.value.result.reason
    assert writes == []
