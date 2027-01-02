"""Gateway housekeeping must not turn malformed retention into immediate deletion."""

import pytest

from gateway.run import _housekeeping_state_db_maintenance
from persistence import SessionId
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.mark.parametrize(("value", "outcome"), [
    ("-0.5", "skip"), ("0.5", "skip"), ("false", "skip"), ("true", "skip"),
    ("-1", "skip"), ("null", "skip"), (".nan", "skip"), (".inf", "skip"),
    ("0", "prune"), ('"0"', "prune"), ("90", "keep"), ("1.0", "keep"),
])
def test_retention_from_yaml(tmp_path, monkeypatch, caplog, value, outcome):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        f"sessions:\n  auto_prune: true\n  vacuum_after_prune: false\n  retention_days: {value}\n",
        encoding="utf-8",
    )
    scope = profile_scope(home=tmp_path)
    with open_persistence(scope) as store:
        seed_session(store, "recent", "cli")
        seed_messages(store, "recent", {"role": "user", "content": "hello"})
        store.sessions.end("recent", "user_exit")

    _housekeeping_state_db_maintenance()

    with open_persistence(scope) as store:
        saved = store.maintenance.export_session(SessionId("recent"))
        assert (saved is None) == (outcome == "prune")
        assert bool(store.state_meta.get("last_auto_prune")) == (outcome != "skip")
    if outcome == "skip":
        assert "sessions.retention_days" in caplog.text
