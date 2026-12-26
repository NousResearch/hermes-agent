"""Tests for the doctor wedged-session check (unknown-fenced admissions)."""

import json
import sqlite3

import pytest

from hermes_cli import doctor as doctor_mod
from hermes_cli import doctor_state

SESSION = "local-64500b3f86e3f242cca1ced3fa5d1dd6d477a09400e73f18644c4a6a866ce658"
ADMISSION = "a3dfb44e36124c32b554d5f35554906e"


def _make_state_db(home, admissions):
    """A minimal state.db holding only the admission ledger the check reads.

    ``admissions`` is a list of ``(admission_id, status, text)`` rows for SESSION, inserted in order.
    """
    home.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(home / "state.db")
    try:
        conn.executescript(
            """
            CREATE TABLE sessions (id TEXT PRIMARY KEY);
            CREATE TABLE session_admissions (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                admission_id TEXT NOT NULL UNIQUE,
                request_id TEXT NOT NULL,
                principal_id TEXT NOT NULL,
                target_session_id TEXT NOT NULL REFERENCES sessions(id),
                payload_json TEXT NOT NULL,
                intent TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
        conn.execute("INSERT INTO sessions(id) VALUES (?)", (SESSION,))
        for n, (admission_id, status, text) in enumerate(admissions, start=1):
            conn.execute(
                "INSERT INTO session_admissions(admission_id, request_id, principal_id, target_session_id, "
                "payload_json, intent, status) VALUES (?, ?, ?, ?, ?, 'queue', ?)",
                (admission_id, f"req-{n}", "sid:user", SESSION, json.dumps({"text": text}), status),
            )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(doctor_mod, "HERMES_HOME", home)
    return home


def _run(capsys):
    finding = doctor_state._check_wedged_sessions(False)
    return finding, capsys.readouterr().out


def test_no_admissions_is_clean(hermes_home, capsys):
    _make_state_db(hermes_home, [])

    finding, out = _run(capsys)

    assert finding.manual_issues == []
    assert "No wedged sessions" in out


def test_missing_state_db_is_clean(hermes_home, capsys):
    finding, out = _run(capsys)

    assert finding.manual_issues == []
    assert "No wedged sessions" in out


def test_one_unknown_is_flagged_with_the_exact_remedy(hermes_home, capsys):
    _make_state_db(hermes_home, [(ADMISSION, "unknown", "Reply with exactly DESKTOP_OK and do nothing else.")])

    finding, out = _run(capsys)

    remedy = f"hermes sessions discard {SESSION} --admission {ADMISSION} --yes"
    assert remedy in out
    assert "Reply with exactly DESKTOP_OK" in out
    assert "local-64500b3f" in out
    assert len(finding.manual_issues) == 1
    assert remedy in finding.manual_issues[0]


def test_unknown_with_queued_followers_shows_the_count(hermes_home, capsys):
    _make_state_db(hermes_home, [
        (ADMISSION, "unknown", "lost turn"),
        ("follow-1", "queued", "next message"),
        ("follow-2", "queued", "another message"),
    ])

    finding, out = _run(capsys)

    assert "2 turn(s) queued behind it" in out
    assert len(finding.manual_issues) == 1


def test_terminal_and_started_only_is_clean(hermes_home, capsys):
    """A live ``started`` turn (even past its heartbeat) and a settled ``terminal`` one are NOT wedges."""
    _make_state_db(hermes_home, [
        ("done-1", "terminal", "finished turn"),
        ("running-1", "started", "live turn"),
    ])

    finding, out = _run(capsys)

    assert finding.manual_issues == []
    assert "No wedged sessions" in out
    assert "discard" not in out
