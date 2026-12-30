"""A search over a directory shows no credential of the secret-bearing files it meets."""

import pytest

from agent.redact import redact_terminal_output

SECRET = "Zx9Qm2Lp" + "7Rt4Wv8N"


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("command", [
    "grep -r PASSWORD .", "grep -rn PASSWORD src deploy", "rg PASSWORD", "cd app && rg -n -C2 PASSWORD .", "git grep PASSWORD",
    "ag PASSWORD", "sudo egrep -R PASSWORD /srv", "find . -name '.env*' | xargs grep PASSWORD",
])
@pytest.mark.parametrize("line", [
    "./app/.env:DB_PASSWORD=" + SECRET, "app/.env:12:DB_PASSWORD=" + SECRET, "app/.env:12:4:db_password=" + SECRET,
    "backup-2024-01/.env-11-DB_PASSWORD=" + SECRET, "C:\\app\\.env:12:DB_PASSWORD=" + SECRET, "/home/u/.bashrc:export API_TOKEN=" + SECRET,
    "\x1b[35mapp/.env\x1b[m\x1b[36m:\x1b[mDB_PASSWORD=" + SECRET,
])
def test_a_line_from_a_secret_file_is_masked(command, line):
    out = redact_terminal_output(f"src/a.py:3:retries = 2\n{line}\nsrc/b.py:9:pass", command)
    assert SECRET not in out
    assert out.startswith("src/a.py:3:retries = 2\n") and out.endswith("\nsrc/b.py:9:pass")


@pytest.mark.parametrize("line", [
    'src/settings.py:3:db_password = load("DB_PASSWORD")', "src/limits.py:7:MAX_TOKENS=4096", "app/.env.example:DB_PASSWORD=change-me-please1",
    "app/.env:PORT=8080", "docs-2024-05-guide.md-3-set DB_PASSWORD first", "Binary file app/.env matches", "app/.env",
])
def test_other_lines_stay_as_they_are(line):
    assert redact_terminal_output(line, "grep -rn PASSWORD .") == line


def test_only_a_search_is_read_by_file_names():
    text = "app/.env:12: api_token=" + SECRET + " is documented here"
    assert redact_terminal_output(text, "cat notes.txt") == text


def test_the_setting_that_turns_masking_off_applies(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    line = "app/.env:DB_PASSWORD=" + SECRET
    assert redact_terminal_output(line, "grep -r PASSWORD .") == line
