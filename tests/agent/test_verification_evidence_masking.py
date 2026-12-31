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
    f'API_KEY="Bearer {OPAQUE}" pnpm run test',
    f"api_key='two {OPAQUE}' pnpm run test",
    f'password="pass {OPAQUE}" pnpm run test',
    f'PGPASSWORD="a\\"b {OPAQUE}" pnpm run test',
    f"api_key='it'\\''s {OPAQUE}' pnpm run test",
    f'API_KEY="" DB_PASSWORD="pass {OPAQUE}" pnpm run test',
    f'SIGNING_KEY="-----BEGIN PGP PRIVATE KEY BLOCK-----\n\n{OPAQUE * 3}\n-----END PGP PRIVATE KEY BLOCK-----" pnpm run test',
    f"api_key={OPAQUE} pnpm run test --base-url https://example.com",
    f"BASE_URL=https://example.com db_password={OPAQUE} pnpm run test",
])
def test_a_credential_in_the_command_is_not_stored(ledger, command):
    root, stored = ledger
    evidence = record_terminal_result(command=command, cwd=root, session_id="s1", exit_code=0, output="ok")
    assert evidence["status"] == "passed" and evidence["canonical_command"] == "pnpm run test"
    shown = json.dumps(evidence) + stored()
    assert TOKEN not in shown and OPAQUE not in shown
    assert "pnpm run test" in evidence["command"]


@pytest.mark.parametrize("line", [f"token {TOKEN}", f"DB_PASSWORD={OPAQUE}", f"GET https://example.com/?api_key={OPAQUE}",
    f'DB_PASSWORD="pass {OPAQUE}"', f'API_KEY="Bearer {OPAQUE}',
    f'API_KEY=\x1b[32m"two {OPAQUE}"\x1b[0m', f'{{"cmd": "API_KEY=", "password": "{OPAQUE}"}}',
    f'["API_KEY=", "--token", "{OPAQUE}"]',
    f'API_KEY="-----BEGIN PRIVATE KEY-----\n{OPAQUE * 3}\n{OPAQUE * 3}',
    f"db_password={OPAQUE}\nlistening on http://localhost:3000", f"http://localhost:3000\nspring.datasource.password={OPAQUE}",
    f"open http://localhost:3000 with api_key={OPAQUE}", f"password: {OPAQUE}\nhttp://localhost:3000",
])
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


@pytest.mark.parametrize("secret", [
    "-----BEGIN PRIVATE KEY-----\n" + "\n".join([OPAQUE * 3] * 25) + "\n-----END PRIVATE KEY-----",
    "ghp_" + OPAQUE * 80,
    '{"password": "' + OPAQUE * 80 + '"}',
    'API_KEY="Bearer ' + f"{OPAQUE} " * 80 + '"',
], ids=["key block", "token", "json", "quoted"])
def test_the_failure_message_behind_a_credential_at_the_cut_is_kept(ledger, secret):
    root, stored = ledger
    message = "AssertionError: expected 3 rows, got 2"
    (root / "out.txt").write_text(f"{'.' * 900}\n{secret}\n{'.' * 900}\n{message}\n")
    (root / "out.py").write_text("print(open('out.txt').read()); raise SystemExit(1)")
    result = run_verify(root, Recipe(name="x", test=[f'"{sys.executable}" out.py']), skip_start=True)
    tail = result.phases[0].output_tail
    record_verify_run(root=root, session_id="s1", ok=False, output=tail)
    assert not result.ok and message in tail and message in stored()
    assert OPAQUE not in tail and OPAQUE not in stored()


def test_ordinary_text_of_a_run_is_stored_as_it_is(ledger):
    root, stored = ledger
    command = 'API_KEY="" pnpm run test --grep "two words" --base-url https://example.com/a?page=2'
    evidence = record_terminal_result(command=command, cwd=root, session_id="s1", exit_code=0, output="ok")
    assert evidence["command"].endswith(command.partition(" ")[2])
    output = 'NAME="two words" https://example.com/a?page=2 expected token count=5, got "6 7"\nmonkey="a b"'
    record_verify_run(root=root, session_id="s1", ok=False, output=output)
    assert json.dumps(output)[1:-1] in stored()


@pytest.mark.parametrize("setting", [f"API_KEY={OPAQUE}", f'API_KEY="Bearer {OPAQUE}"', f"U=https://example.com api_key={OPAQUE}"])
def test_the_reminder_about_a_run_without_a_status(ledger, setting):
    root, _ = ledger
    record_terminal_result(command=f"{setting} pnpm run test || true", cwd=root, session_id="s1", exit_code=0)
    mark_workspace_edited(session_id="s1", cwd=root, paths=[str(root / "app.js")])
    nudge = build_verify_on_stop_nudge(session_id="s1", changed_paths=[str(root / "app.js")])
    assert "pnpm run test || true" in nudge and OPAQUE not in nudge
