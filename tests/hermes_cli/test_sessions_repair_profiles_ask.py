"""``--legacy-main ask``: per-row decisions for the rows the plain report refuses.

The other ``--legacy-main`` modes never touch a standalone profile's own ``agent:main`` rows (the
island contract) and refuse named-profile rows without an explicit guess. ``ask`` opens the decision
per row with the row's own content — key, title, first user message — and lets the operator rekey
or keep it; every chosen repair flows through the same ``--apply`` snapshot + idempotency as the
bulk modes. EOF (a non-interactive caller) keeps everything: a repair that cannot be asked about
must not guess. A ``KeyboardInterrupt`` keeps every row it did not reach and stops asking.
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


def test_ask_reason_says_awaiting_operator(island, monkeypatch):
    """The report's reason names the decision state, not the mode."""
    report = _report_with(legacy_main="ask")
    reasons = [f["reason"] for f in report["findings"]
               if f["kind"] == "legacy_main" and f["store"] == "wa"]
    assert reasons and all("awaiting operator decision" in r for r in reasons)


def test_ask_rekey_via_stdin_and_idempotent(island, monkeypatch, capsys):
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


def test_explicit_k_keeps_the_row(island, monkeypatch):
    """Answering k keeps the row and the store; the run's report says so."""
    monkeypatch.setattr("builtins.input", lambda _q: "k")
    before = _dump(island["wa"] / "state.db")
    out = _captured()
    with out:
        assert _run(apply=True, yes=True, legacy_main="ask") == 0
    assert _dump(island["wa"] / "state.db") == before
    assert "kept by the operator" in out.out.getvalue()


def test_keyboard_interrupt_answer_stands_rest_kept(island, monkeypatch):
    """KI mid-run: the answered row's rekey still applies, the un-asked row is kept with the
    interruption reason, the store changes only for the answered row, and the apply completes."""
    calls: list[str] = []

    def fake_input(question: str = "") -> str:
        calls.append(question)
        if len(calls) == 1:
            return "r"
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", fake_input)
    _seed_island(island["wa"], "wa-second", "agent:main:local:dm:wa-second", "")
    out = _captured()
    with out:
        assert _run(apply=True, yes=True, legacy_main="ask") == 0
    assert len(calls) == 2  # the second row was asked exactly once, then the run stopped
    # The pre-apply report names the un-asked row's fate; the answered row's rekey is applied.
    assert "interrupted before it was asked" in out.out.getvalue()
    db = _store(island["wa"])
    try:
        assert session_row(db, "wa-local")["session_key"] == "agent:wa:local:dm:wa-local"
        assert session_row(db, "wa-second")["session_key"] == "agent:main:local:dm:wa-second"
    finally:
        db.close()
    # A fresh report lists only the untouched row, awaiting again (nothing persists from the run).
    report = _report_with(legacy_main="ask")
    rows = {f["subject"]: f for f in report["findings"]
            if f["kind"] == "legacy_main" and f["store"] == "wa"}
    assert set(rows) == {"wa-second"}
    assert "awaiting operator decision" in rows["wa-second"]["reason"]




def test_same_session_id_in_two_stores_answers_do_not_leak(island, tmp_path, monkeypatch):
    """The copied-state.db state: profile wa AND profile wb both hold session id `wa-local`.
    Answer k to wa's copy and r to wb's copy: only wb's row rekeys; wa's store stays
    byte-identical. (decisions/briefs/not-askable are keyed per store.)"""
    from hermes_cli.profiles import create_profile
    create_profile("wb", no_alias=True, no_skills=True)
    root = island["root"]
    wb_home = root / "profiles" / "wb"
    (wb_home / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    _seed_island(wb_home, "wa-local", "agent:main:local:dm:wa-local", "")
    before_wa = _dump(island["wa"] / "state.db")
    answers = iter(["k", "r"])

    def fake_input(question: str = "") -> str:
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    out = _captured()
    with out:
        assert _run(apply=True, yes=True, legacy_main="ask") == 0
    # wb's copy rekeyed:
    db = _store(wb_home)
    try:
        assert session_row(db, "wa-local")["session_key"] == "agent:wb:local:dm:wa-local"
    finally:
        db.close()
    # wa's copy untouched (operator said keep there):
    assert _dump(island["wa"] / "state.db") == before_wa
    # wa's row still reports as legacy on the next run (awaiting again), wb's does not.
    report = _report_with(legacy_main="ask")
    stores = {f["store"]: f for f in report["findings"]
              if f["kind"] == "legacy_main" and f["subject"] == "wa-local"}
    assert set(stores) == {"wa"}, sorted(stores)


def test_json_apply_ask_never_prompts(island, monkeypatch):
    """--json --apply --legacy-main ask: no prompt at all, exit 0, store untouched."""
    monkeypatch.setattr("builtins.input", lambda _q: (_ for _ in ()).throw(AssertionError("prompted!")))
    before = _dump(island["wa"] / "state.db")
    with _captured():
        assert _run(apply=True, json=True, legacy_main="ask") == 0
    assert _dump(island["wa"] / "state.db") == before


def test_report_mode_still_leaves_the_island_alone(island):
    """The island contract holds for every non-ask mode: report, rekey, move."""
    before = _dump(island["wa"] / "state.db")
    for mode in ("report", "rekey", "move"):
        report = _report_with(legacy_main=mode)
        assert not [f for f in report["findings"] if f["store"] == "wa"], mode
    assert _run(apply=True, legacy_main="rekey") == 0
    assert _run(apply=True, legacy_main="move") == 0
    assert _dump(island["wa"] / "state.db") == before


def _captured(raises: type | None = None):
    """Run the caller's body with stdout+stderr captured; optionally swallow one raise."""
    import contextlib
    import io

    class _Ctx:
        def __enter__(self):
            self.out, self.err, self.exc = io.StringIO(), io.StringIO(), None
            self.cm_out = contextlib.redirect_stdout(self.out)
            self.cm_err = contextlib.redirect_stderr(self.err)
            self.cm_out.__enter__()
            self.cm_err.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            self.cm_err.__exit__(exc_type, exc, tb)
            self.cm_out.__exit__(exc_type, exc, tb)
            if raises is not None and exc_type is raises:
                self.exc = exc
                return True  # swallow the expected raise
            return False

    return _Ctx()
