import runpy
import sqlite3

import storage_errors


def test_missing_foreign_key_constant(monkeypatch):
    monkeypatch.delattr(sqlite3, "SQLITE_CONSTRAINT_FOREIGNKEY", raising=False)
    classify = runpy.run_path(storage_errors.__file__)["classify_persistence_error"]
    error = sqlite3.IntegrityError("constraint")
    error.sqlite_errorcode = 787
    assert classify(error) == "session_row_missing"
    error.sqlite_errorcode = 19
    assert classify(error) == "unknown"
