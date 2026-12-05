"""Tests for skills/apple/apple-notes/scripts/add_note.py — non-interactive note creation."""

import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "skills" / "apple" / "apple-notes" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import add_note

INJECTION = 'x" & (do shell script "touch pwned") & "'


def _ok(*_args, **_kwargs):
    return subprocess.CompletedProcess([], 0, "", "")


def test_user_text_travels_as_argv_never_as_script_source(tmp_path):
    """Title, folder and body reach osascript only as `on run argv` data; the script is constant."""
    body_file = tmp_path / "body.txt"
    body_file.write_text(f"line one\n\n{INJECTION}\n", encoding="utf-8")
    with mock.patch.object(add_note.subprocess, "run", side_effect=_ok) as run:
        rc = add_note.main(["--title", INJECTION, "--folder", INJECTION, "--body-file", str(body_file)])
    assert rc == 0
    cmd = run.call_args.args[0]
    assert cmd[:3] == ["osascript", "-e", add_note.SCRIPT]
    assert "on run argv" in add_note.SCRIPT
    assert cmd[3] == INJECTION  # folder: passed through as data, unchanged
    note = cmd[4]
    assert INJECTION not in note  # quotes are HTML-escaped inside the note body
    assert note.startswith("<div><h1>x&quot; &amp; (do shell script")
    assert "<div>line one</div><div><br></div>" in note  # blank line kept as an empty paragraph
    assert len(cmd) == 5


def test_default_folder_and_inline_body():
    with mock.patch.object(add_note.subprocess, "run", side_effect=_ok) as run:
        assert add_note.main(["--title", "T", "--body", "a <b>"]) == 0
    cmd = run.call_args.args[0]
    assert cmd[3] == ""  # empty folder -> script uses the default folder
    assert cmd[4] == "<div><h1>T</h1></div><div>a &lt;b&gt;</div>"


def test_osascript_failure_is_reported_with_its_exit_code(capsys):
    failed = subprocess.CompletedProcess([], 1, "", 'Notes got an error: Can\'t get folder "Nope".')
    with mock.patch.object(add_note.subprocess, "run", return_value=failed):
        assert add_note.main(["--title", "t", "--folder", "Nope"]) == 1
    assert "Nope" in capsys.readouterr().err


@pytest.mark.parametrize(
    "exc, code",
    [(FileNotFoundError(), 127), (subprocess.TimeoutExpired("osascript", 60), 124)],
)
def test_missing_osascript_or_hang_fails_cleanly(exc, code, capsys):
    with mock.patch.object(add_note.subprocess, "run", side_effect=exc):
        assert add_note.main(["--title", "t"]) == code
    assert capsys.readouterr().err



def test_unreadable_body_file_or_oversized_note_fails_cleanly(tmp_path, capsys):
    """A missing or non-UTF-8 --body-file, or a note too large for argv (E2BIG), is one line on stderr."""
    bad = tmp_path / "latin1.txt"
    bad.write_bytes(b"caf\xe9")
    with mock.patch.object(add_note.subprocess, "run", side_effect=_ok) as run:
        assert add_note.main(["--title", "t", "--body-file", str(tmp_path / "missing.txt")]) == 1
        assert add_note.main(["--title", "t", "--body-file", str(bad)]) == 1
    run.assert_not_called()
    with mock.patch.object(add_note.subprocess, "run", side_effect=OSError(7, "Argument list too long")):
        assert add_note.main(["--title", "t", "--body", "x"]) == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err and len(err.strip().splitlines()) == 3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
