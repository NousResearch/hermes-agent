"""The verification ledger keeps no credential: neither its rows nor what ``verification_status`` returns."""

import json
import sqlite3
import sys

import pytest

from agent.verification_evidence import (
    mark_workspace_edited, record_terminal_result, record_verify_run, verification_status,
)
from agent.verification_stop import build_verify_on_stop_nudge
from agent.verify.recipes import Recipe
from agent.verify.runner import run_verify

TOKEN = "ghp_" + "Ab3dEf9hIj2kLm5nOp8qRs1tUv4wXy7z" + "0123"
OPAQUE = "Zq81mXv0Lr4Tn6Wy2Bp9"


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "1")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": "vitest"}}))
    (tmp_path / "pnpm-lock.yaml").write_text("")

    def stored() -> str:
        with sqlite3.connect(tmp_path / ".hermes" / "verification_evidence.db") as conn:
            rows = conn.execute("SELECT * FROM verification_events").fetchall()
        assert rows
        return json.dumps([rows, verification_status(session_id="s1", cwd=tmp_path)])

    return tmp_path, stored


@pytest.mark.parametrize("command", [
    f"pnpm run test --token={TOKEN}",
    f"API_KEY={OPAQUE} pnpm run test",
    f"pnpm run test --base-url 'https://bob:{OPAQUE}@example.com/'",
    f"pnpm run test --base-url 'https://example.com/?access_token={OPAQUE}'",
])
def test_a_credential_in_the_command_is_not_stored(ledger, command):
    root, stored = ledger
    evidence = record_terminal_result(command=command, cwd=root, session_id="s1", exit_code=0, output="ok")
    assert evidence["status"] == "passed" and evidence["canonical_command"] == "pnpm run test"
    shown = json.dumps(evidence) + stored()
    assert TOKEN not in shown and OPAQUE not in shown
    assert "pnpm run test" in evidence["command"]


@pytest.mark.parametrize("line", [f"token {TOKEN}", f"DB_PASSWORD={OPAQUE}", f"GET https://example.com/?api_key={OPAQUE}"])
def test_a_credential_in_the_output_of_hermes_verify_is_not_stored(ledger, line):
    root, stored = ledger
    record_verify_run(root=root, session_id="s1", ok=False, output=f"booting\n{line}\ndone")
    shown = stored()
    assert TOKEN not in shown and OPAQUE not in shown
    assert "booting" in shown and "done" in shown


def test_the_cut_of_a_long_output_does_not_split_a_credential(ledger):
    root, stored = ledger
    for before in range(630, 667, 6):  # the head that is kept ends inside the token
        record_verify_run(root=root, session_id="s1", ok=False, output="." * before + " " + TOKEN + " " + "." * 3000)
    assert TOKEN[:12] not in stored()


def test_the_cut_of_a_phase_output_does_not_part_a_value_from_its_name(ledger):
    root, stored = ledger
    # 2,000 characters from the end is inside the first line.
    (root / "out.py").write_text(f"print('DB_PASSWORD={OPAQUE}'); print('.' * 1978)")
    result = run_verify(root, Recipe(name="x", test=[f'"{sys.executable}" out.py']), skip_start=True)
    tail = result.phases[0].output_tail
    record_verify_run(root=root, session_id="s1", ok=True, output=tail)
    assert tail.endswith("." * 1978 + "\n")
    assert OPAQUE not in stored()


def test_the_reminder_about_a_run_without_a_status(ledger):
    root, _ = ledger
    record_terminal_result(command=f"API_KEY={OPAQUE} pnpm run test || true", cwd=root, session_id="s1", exit_code=0)
    mark_workspace_edited(session_id="s1", cwd=root, paths=[str(root / "app.js")])
    nudge = build_verify_on_stop_nudge(session_id="s1", changed_paths=[str(root / "app.js")])
    assert "pnpm run test || true" in nudge and OPAQUE not in nudge
