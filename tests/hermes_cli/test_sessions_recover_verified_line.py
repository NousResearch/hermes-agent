"""``hermes sessions recover``'s result line follows the report's ``verified`` field (Fix Pack 2, item 1): a salvage
whose every row was copied but whose output fails a verification check (here a prefix naming a prompt body the source
lacks, so the output's foreign key check fails) is complete and not verified, and the command says so instead of
printing the verified line."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.sessions_cmd import _cmd_recover, _print_recovery_verdict
from tests.persistence_sqlite_v2.test_admin_v2 import _raw, _seed, _store

_VERIFIED_LINE = (
    "✓ Recovered database verified at: {output}\n"
    "  The active session database was not changed.\n"
    "  Review the JSON report before installing this database.\n"
)
_NOT_VERIFIED_LINE = (
    "! Recovered database is complete but NOT verified: {output}\n"
    "  At least one verification check failed.\n"
    "  The active session database was not changed.\n"
    "  Do not install it before reading verification.errors in the JSON report.\n"
)
_SECOND_FILE_LINES = (
    "  Large messages are in a second file: {bodies}\n"
    "  Install both, or the store will not open: the first as state.db, the second as payloads.db.\n"
    "  Move the old projections.db away too, then run `hermes sessions repair` to recreate it.\n"
)


@pytest.fixture(autouse=True)
def _sqlite_v2_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # a file target uses the provider configured for the current home
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "config.yaml").write_text("persistence:\n  provider: sqlite-v2\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))


def _source(tmp_path: Path, *, drop_prompt_body: bool) -> Path:
    db = _store(tmp_path / "home")
    _seed(db, "s1", messages=2)
    if drop_prompt_body:
        # the prefix keeps naming the body; foreign keys are off on this connection, as on a damaged store
        with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
            conn.execute("PRAGMA foreign_keys = OFF")
            conn.execute("DELETE FROM prefix_prompts")
    return db


def _recover(source: Path, output: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, str, dict]:
    args = SimpleNamespace(source=source, output=output, inspect_only=False, allow_partial=False, report=None,
                           work_dir=None, chunk_size=1000)
    code = _cmd_recover(args)
    printed = capsys.readouterr().out
    report = json.loads(output.with_name(output.name + ".recovery.json").read_text(encoding="utf-8"))
    return code, printed, report


def test_complete_unverified_salvage_says_not_verified(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    source = _source(tmp_path, drop_prompt_body=True)
    output = tmp_path / "out" / "recovered.db"
    output.parent.mkdir()
    code, printed, report = _recover(source, output, capsys)
    assert report["complete"] is True and report["verified"] is False and report["payloads"] == "copied"
    assert report["verification"]["errors"], "the failed check is named in the report's verification.errors"
    assert _NOT_VERIFIED_LINE.format(output=output) in printed
    assert "Recovered database verified" not in printed
    assert "Install both" not in printed                   # no install steps for an output not to be installed
    prose = printed.replace(str(output), "<output>")      # the paths printed are not prose
    for word in re.finditer(r"\bverified\b", prose, re.IGNORECASE):
        assert prose[:word.start()].lower().endswith("not "), prose
    assert code == 1                                       # a complete, unverified output is not a success
    assert _raw(output, "SELECT count(*) FROM prefixes") == [(1,)]


def test_complete_verified_salvage_prints_the_verified_line_then_the_second_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    source = _source(tmp_path, drop_prompt_body=False)
    output = tmp_path / "out" / "recovered.db"
    output.parent.mkdir()
    code, printed, report = _recover(source, output, capsys)
    assert report["complete"] is True and report["verified"] is True
    bodies = output.resolve().with_name("recovered.db.payloads.db")
    assert report["payloads"] == "copied" and report["payloads_output"] == str(bodies) and bodies.is_file()
    assert printed.endswith(_VERIFIED_LINE.format(output=output) + _SECOND_FILE_LINES.format(bodies=bodies))
    assert "NOT verified" not in printed
    assert code == 0


@pytest.mark.parametrize(("verified", "expected", "code"), [(True, _VERIFIED_LINE, 0), (False, _NOT_VERIFIED_LINE, 1)])
def test_the_verdict_follows_the_verified_field_of_a_complete_report(
    verified: bool, expected: str, code: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    output = tmp_path / "recovered.db"
    report = {"complete": True, "verified": verified, "verification": {"errors": [] if verified else ["x"]}}
    assert _print_recovery_verdict(report, output, False) == code
    assert capsys.readouterr().out == expected.format(output=output)


def test_complete_unverified_salvage_exits_1_from_the_process(tmp_path: Path):
    # the process exit code a script reads, through `hermes sessions recover` itself
    source = _source(tmp_path, drop_prompt_body=True)
    output = tmp_path / "out" / "recovered.db"
    output.parent.mkdir()
    result = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "sessions", "recover", "--source", str(source),
         "--output", str(output), "--work-dir", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2], env=os.environ.copy(), capture_output=True, text=True,
        timeout=120, check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert _NOT_VERIFIED_LINE.format(output=output) in result.stdout
    report = json.loads(output.with_name(output.name + ".recovery.json").read_text(encoding="utf-8"))
    assert report["complete"] is True and report["verified"] is False
