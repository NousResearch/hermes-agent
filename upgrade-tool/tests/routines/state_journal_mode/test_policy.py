"""A refused WAL switch is not proof of a safe downgrade."""

from sqlite3 import OperationalError
from unittest.mock import Mock

import pytest

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.state_journal_mode.since_0_21_3 import run, safe


def scripted(*answers):
    calls = []
    replies = iter(answers)

    def execute(sql):
        calls.append(sql)
        value = 123 if "busy_timeout" in sql else next(replies)
        if isinstance(value, Exception):
            raise value
        result = Mock()
        result.fetchone.return_value = (value,)
        return result

    db = Mock()
    db.execute.side_effect = execute
    return db, calls


def test_fallback(state: State) -> None:
    assert safe((3, 6)) and not safe((3, 7))
    db, calls = scripted(
        "delete", *[OperationalError("disk I/O error") for _ in range(3)], "delete", "delete"
    )
    state.extra.enable_wal = True
    run(db, state)
    assert calls.count("PRAGMA journal_mode=WAL") == 3
    assert calls[-3:] == ["PRAGMA busy_timeout=0", "PRAGMA journal_mode=DELETE", "PRAGMA busy_timeout=123"]


def test_retry_other_error(state: State) -> None:
    db, calls = scripted("delete", OperationalError("disk I/O error"), OperationalError("not authorized"))
    state.extra.enable_wal = True
    with pytest.raises(OperationalError, match="not authorized"):
        run(db, state)
    assert "PRAGMA journal_mode=DELETE" not in calls


def test_delete_verification_and_sticky_wal(state: State) -> None:
    state.extra.journal_policy = "delete"
    db, calls = scripted("wal")
    run(db, state)
    assert calls == ["PRAGMA journal_mode"]
    db, calls = scripted("delete", "persist")
    with pytest.raises(OperationalError, match="DELETE"):
        run(db, state)
    assert calls[-1] == "PRAGMA busy_timeout=123"
