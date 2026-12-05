"""``--include-standalone``: non-interactive rekey for a standalone profile's own rows.

Operators of profiles whose `agent:main:` rows are definitionally their own history (the
profile runs its own gateway and never shared the default bot) should not have to answer a
prompt per row. With `--legacy-main rekey --include-standalone`, those rows rekey in bulk —
but only when the store's own routing index routes the row, which is what makes it the
profile's own history rather than a stray. Without the flag, nothing changes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.hermes_cli.test_sessions_repair_profiles import _dump, _local_origin, _run, _store


def _report_with(**kw) -> dict:
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert _run(json=True, **kw) == 0
    return json.loads(buf.getvalue())


def _seed_island(home: Path, sid: str, key: str, scope: str, *, route: bool = True) -> None:
    db = _store(home)
    try:
        entry = json.dumps({
            "session_id": sid, "route": key,
            "entry": {"session_id": sid, "session_key": key,
                      "origin": json.loads(_local_origin(key.rsplit(":", 1)[-1]))},
            "policy": {"source": "local"},
        })
        seed_session(db, sid, "local", session_key=key, chat_id=key.rsplit(":", 1)[-1],
                     chat_type="dm", profile_name="default", system_prompt="sys",
                     origin_json=_local_origin(key.rsplit(":", 1)[-1]))
        seed_messages(db, sid, {"role": "user", "content": f"first message of {sid}"})
        if route:
            db.routing.upsert_routing_entry(key, json.dumps(json.loads(entry)["entry"]), routing_scope=scope)
    finally:
        db.close()


@pytest.fixture
def island(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_cli.sessions_cmd_repair_profiles.default_snapshot", lambda store: "snap")
    from hermes_cli.profiles import create_profile
    create_profile("wa", no_alias=True, no_skills=True)
    wa_home = root / "profiles" / "wa"
    (wa_home / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    _seed_island(wa_home, "wa-routed", "agent:main:local:dm:wa-routed", "", route=True)
    _seed_island(wa_home, "wa-unrouted", "agent:main:local:dm:wa-unrouted", "", route=False)
    return {"root": root, "wa": wa_home}


def test_rekey_include_standalone_rekeys_routed_rows_and_skips_unrouted(island, monkeypatch, capsys):
    """The bulk path: routed rows rekey, unrouted rows stay report-only."""
    monkeypatch.setattr(
        "hermes_cli.sessions_cmd_repair_profiles.resolve_ask_decisions", lambda *a, **k: None)
    report = _report_with(legacy_main="rekey", include_standalone=True)
    wa_rows = {f["subject"]: f for f in report["findings"]
               if f["kind"] == "legacy_main" and f["store"] == "wa"}
    assert set(wa_rows) == {"wa-routed", "wa-unrouted"}
    assert wa_rows["wa-routed"]["action"] == "rekey to agent:wa:"
    assert "action" not in wa_rows["wa-unrouted"] or not wa_rows["wa-unrouted"]["action"]

    assert _run(apply=True, yes=True, legacy_main="rekey", include_standalone=True) == 0
    db = _store(island["wa"])
    try:
        assert session_row(db, "wa-routed")["session_key"] == "agent:wa:local:dm:wa-routed"
        assert session_row(db, "wa-unrouted")["session_key"] == "agent:main:local:dm:wa-unrouted"
    finally:
        db.close()
    # Idempotent: the rekeyed row is gone from the findings; the unrouted one still reports.
    follow = _report_with(legacy_main="rekey", include_standalone=True)
    wa_after = {f["subject"] for f in follow["findings"]
                if f["kind"] == "legacy_main" and f["store"] == "wa"}
    assert wa_after == {"wa-unrouted"}


def test_without_flag_nothing_changes(island, monkeypatch):
    """Default behavior holds: rekey without the flag leaves the island untouched."""
    monkeypatch.setattr(
        "hermes_cli.sessions_cmd_repair_profiles.resolve_ask_decisions", lambda *a, **k: None)
    before = _dump(island["wa"] / "state.db")
    report = _report_with(legacy_main="rekey")
    assert not [f for f in report["findings"] if f["store"] == "wa"]
    assert _run(apply=True, yes=True, legacy_main="rekey") == 0
    assert _dump(island["wa"] / "state.db") == before


def test_flag_is_ignored_with_other_modes(island, monkeypatch, capsys):
    """--include-standalone without rekey warns and does nothing to the island."""
    import io
    import contextlib
    monkeypatch.setattr(
        "hermes_cli.sessions_cmd_repair_profiles.resolve_ask_decisions", lambda *a, **k: None)
    before = _dump(island["wa"] / "state.db")
    err = io.StringIO()
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        assert _run(legacy_main="report", include_standalone=True) == 0
    assert "only matters with --legacy-main rekey" in err.getvalue()
    assert _run(apply=True, yes=True, legacy_main="move", include_standalone=True) == 0
    assert _dump(island["wa"] / "state.db") == before
