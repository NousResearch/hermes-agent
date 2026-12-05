"""``--legacy-main ask``: per-row decisions for the rows the plain report refuses.

The other ``--legacy-main`` modes never touch a standalone profile's own ``agent:main`` rows (the
island contract) and refuse named-profile rows without an explicit guess. ``ask`` opens the decision
per row with the row's own content — key, title, first user message — and lets the operator rekey,
move, or keep it; every chosen repair flows through the same ``--apply`` snapshot + idempotency as
the bulk modes. EOF (a non-interactive caller) keeps everything: a repair that cannot be asked
about must not guess.
"""

from __future__ import annotations

import json
import sqlite3
from argparse import Namespace
from pathlib import Path

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import policy_key
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.hermes_cli.test_sessions_repair_profiles import _dump, _local_origin, _run, _store


def _seed_island(home: Path, sid: str, key: str, scope: str) -> None:
    """One standalone-profile row exactly as the island test seeds it: session + policy receipt +
    the gateway's own routing entry, all under the legacy namespace."""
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
        db.state_meta.set(policy_key(sid), entry)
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
    _seed_island(wa_home, "wa-local", "agent:main:local:dm:wa-local", "")
    return {"root": root, "wa": wa_home}


def _answers(*answers: str):
    it = iter(answers)
    return lambda _q: next(it)


def _report_with(**kw) -> dict:
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert _run(json=True, **kw) == 0
    return json.loads(buf.getvalue())


def test_ask_lists_standalone_rows_and_eof_keeps_them(island, capsys, monkeypatch):
    """ask opens the island: the report names the row, EOF (nothing answered) keeps it."""
    import io
    import contextlib
    monkeypatch.setattr("builtins.input", lambda _q: (_ for _ in ()).throw(EOFError))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert _run(legacy_main="ask") == 0
    out = buf.getvalue()
    assert "legacy agent:main key 'agent:main:local:dm:wa-local'" in out
    assert "standalone wa store" in out
    before = _dump(island["wa"] / "state.db")
    with contextlib.redirect_stdout(buf):
        assert _run(apply=True, legacy_main="ask") == 0
    assert _dump(island["wa"] / "state.db") == before
    # --json stays promptless (automation reads, never answers): EOF-proof by construction.
    report = _report_with(legacy_main="ask")
    assert [f["store"] for f in report["findings"] if f["kind"] == "legacy_main"] == ["wa"]


def test_ask_rekey_adopts_the_islands_own_history(island, monkeypatch, capsys):
    """Answering r rekeys the row through the shared apply path; a re-run finds nothing."""
    monkeypatch.setattr(
        "hermes_cli.sessions_cmd_repair_profiles.resolve_ask_decisions",
        None)  # replaced below; keep the import surface honest

    from hermes_cli import sessions_cmd_repair_profiles as scmd

    def fake_resolve(plan, session, *, prompt=None):
        for finding in [f for f in plan.findings if f.kind == "legacy_main"]:
            st = plan.by_profile[finding.store]
            sid = finding.subject
            finding.action = f"rekey to agent:{st.profile}:"
            finding.reason = None
            finding._fix = (lambda s, st=st, i=sid:
                            {"rekeyed": s.db(st).rekey_legacy_main_sessions([i], st.profile)})

    monkeypatch.setattr(scmd, "resolve_ask_decisions", fake_resolve)
    code = _run(apply=True, yes=True, legacy_main="ask")
    assert code == 0
    db = _store(island["wa"])
    try:
        assert session_row(db, "wa-local")["session_key"] == "agent:wa:local:dm:wa-local"
    finally:
        db.close()
    # Idempotent: the rekeyed store has no agent:main rows left.
    follow = _report_with(legacy_main="ask")
    assert not [f for f in follow["findings"] if f["store"] == "wa"]


def test_ask_prompt_wiring_via_stdin(island, monkeypatch, capsys):
    """The real ask path: stdin answers r; the chosen fix lands with --apply and is idempotent."""
    asked: list[str] = []

    def fake_input(question: str = "") -> str:
        asked.append(question)
        return "r"

    monkeypatch.setattr("builtins.input", fake_input)
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert _run(apply=True, legacy_main="ask") == 0
    assert asked and "first message of wa-local" in asked[0]
    db = _store(island["wa"])
    try:
        assert session_row(db, "wa-local")["session_key"] == "agent:wa:local:dm:wa-local"
    finally:
        db.close()
    with contextlib.redirect_stdout(buf):
        assert _run(apply=True, legacy_main="ask") == 0
    assert "No crossed-profile state found" in buf.getvalue()


def test_report_mode_still_leaves_the_island_alone(island):
    """The island contract holds for every non-ask mode: report, rekey, move."""
    before = _dump(island["wa"] / "state.db")
    for mode in ("report", "rekey", "move"):
        report = _report_with(legacy_main=mode)
        assert not [f for f in report["findings"] if f["store"] == "wa"], mode
    _run(apply=True, legacy_main="rekey")
    _run(apply=True, legacy_main="move")
    assert _dump(island["wa"] / "state.db") == before
