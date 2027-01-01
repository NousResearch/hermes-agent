"""Import timestamp boundaries and the foreign import's text fields."""

import pytest

from persistence import SessionId
from persistence.housekeeping.maintenance import ForeignOrigin, ForeignTurn


@pytest.mark.parametrize("epoch", [-0.000001, 0, 981173106.123456, 4200000000, 4200000000.000001])
def test_import_timestamp_trust_window(backend, scope_a, monkeypatch, epoch):
    store_a = backend.open(scope_a)
    monkeypatch.setattr("time.time", lambda: 1780000000.0)
    sid = SessionId("import-clock")
    payload = {"id": sid, "source": "cli", "started_at": epoch, "messages": []}
    result = store_a.maintenance.import_sessions([payload])
    # A start inside [0, 4200000000] is accepted; one outside it refuses the whole payload.
    if 0 <= epoch <= 4200000000:
        assert result.ok and result.imported == 1
        assert store_a.sessions.get(sid).started_at == float(epoch)
        assert store_a.maintenance.import_sessions([payload]).skipped == 1
    else:
        assert not result.ok
        assert result.errors == ({"index": 0, "error": "session.started_at must be a supported Unix timestamp", "session_id": sid},)
        assert store_a.sessions.get(sid) is None


@pytest.mark.parametrize("tool,title,cwd,field", [("claude", 42, None, "title"), ("claude", "title", 42, "cwd"), (42, "title", None, "source")])
def test_foreign_import_rejects_nontext_session_fields(backend, scope_a, tool, title, cwd, field):
    store_a = backend.open(scope_a)
    origin = ForeignOrigin(tool=tool, path="/history")
    with pytest.raises(ValueError, match=f"^{field} must be a string$"):
        store_a.maintenance.import_foreign_history(origin, (ForeignTurn("user", "first"),), title=title, cwd=cwd, profile="p")
    assert store_a.maintenance.find_foreign_import(origin) is None
