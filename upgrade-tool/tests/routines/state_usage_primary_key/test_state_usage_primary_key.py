"""Writable-open contract: state-usage-primary-key."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.lib.sqlitex import index_exists, primary_key
from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.state_usage_primary_key.ddl import HEAL_DDL


def test_state_usage_primary_key(db: Connection, state: State, exercise: Callable[[], None]) -> None:
    db.execute(HEAL_DDL.replace("billing_mode, task)", "billing_mode)"))
    db.execute("insert into session_model_usage(session_id,model,input_tokens) values('gone','m',12)")
    exercise()
    assert primary_key(db, "session_model_usage") == (
        "session_id",
        "model",
        "billing_provider",
        "billing_base_url",
        "billing_mode",
        "task",
    )
    assert db.execute("select session_id,model,input_tokens,task from session_model_usage").fetchall() == [
        ("gone", "m", 12, "")
    ]
    assert index_exists(db, "idx_session_model_usage_model")
