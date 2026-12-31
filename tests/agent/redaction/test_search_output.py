"""A search over a directory shows no credential of the secret-bearing files it meets."""

import time

import pytest

from agent.redact import redact_terminal_output
from agent.redaction.search_output import mask_search_output

SECRET = "Zx9Qm2Lp" + "7Rt4Wv8N"


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("command", [
    "grep -r PASSWORD .", "grep -rn PASSWORD src deploy", "rg PASSWORD", "cd app && rg -n -C2 PASSWORD .", "git grep PASSWORD",
    "ag PASSWORD", "sudo egrep -R PASSWORD /srv", "find . -name '.env*' | xargs grep PASSWORD", "/usr/bin/grep -r PASSWORD .",
    "rg.exe PASSWORD", "ls\ngrep -r PASSWORD .", "LC_ALL=C grep -r PASSWORD .", "bash -c 'grep -r PASSWORD .'",
    "ssh host \"grep -r PASSWORD .\"", "find . -name x -exec grep -H PASSWORD {} +", "(cd app && rg PASSWORD)", "if ! grep -r PASSWORD .; then ls; fi",
    "timeout 30 grep -rn PASSWORD app", "bash -lc \"grep -rn PASSWORD app\"", "find . -name x \\\n  -exec grep -H PASSWORD {} +", "cat a.txt; rg PASSWORD",
    "git commit -qm \"Fix issue #12\" && git grep -n PASSWORD",
])
@pytest.mark.parametrize("place, setting", [
    ("./app/.env:", "DB_PASSWORD="), ("app/.env:12:", "DB_PASSWORD="), ("app/.env:12:4:", "db_password="),
    ("backup-2024-01/.env-11-", "DB_PASSWORD="), ("./my-app/.env-", "DB_PASSWORD="), ("a-b-c-d-e-f-g-h-i-j/.env-7-", "export API_TOKEN="),
    ("C:\\app\\.env:12:", "DB_PASSWORD="), ("/home/u/.bashrc:", "export API_TOKEN="),
])
def test_a_line_from_a_secret_file_is_masked(command, place, setting):
    out = redact_terminal_output(f"src/a.py:3:retries = 2\n{place}{setting}{SECRET}\nsrc/b.py:9:pass", command)
    assert out == f"src/a.py:3:retries = 2\n{place}{setting}***\nsrc/b.py:9:pass"


@pytest.mark.parametrize("line", [
    "home/.hermes/config.yaml-      x-api-key: {}", "home/.netrc-  password {}", "./home/.pgpass-db.internal:5432:app:bob:{}",
    "my-app/.env-#OLD_API_KEY={}", "./home/.npmrc-//npm.corp.internal/:_authToken={}", "./home/.npmrc-2-//npm.corp.internal/:_authToken={}",
    "./home/.pgpass-2-ab12.tsdb.cloud.internal:31234:tsdb:bob:{}",
])
def test_an_unnumbered_context_line_is_masked_like_a_direct_read(line):
    assert redact_terminal_output(line.format(SECRET), "grep -r -A2 x home") == line.format("***")


@pytest.mark.parametrize("command", ["A=1\n" * 25_000, "\n" * 100_000, "a=(/" * 25_000, "a=" + "b0=f(c);" * 12_000])
def test_a_long_command_is_read_in_one_pass(command):
    start = time.perf_counter()
    mask_search_output("ok", command, lambda _name: True, lambda text: text)
    assert time.perf_counter() - start < 2


def test_a_coloured_line_is_masked():
    line = "\x1b[35mapp/.env\x1b[m\x1b[36m:\x1b[mDB_PASSWORD=" + SECRET
    assert SECRET not in redact_terminal_output(line, "grep -r --color=always PASSWORD .")


@pytest.mark.parametrize("before", ["app/.env:", "app/.env:12:", "app/.env:12:5:", "app/.env-12-", "app/.env-"])
def test_the_file_text_starts_behind_the_numbers(before):
    seen = []
    mask_search_output(before + "PORT=8080", "rg PORT", lambda name: name == "app/.env", lambda text: seen.append(text) or text)
    assert seen == ["PORT=8080"]


@pytest.mark.parametrize("line", [
    'src/settings.py:3:db_password = load("DB_PASSWORD")', "src/limits.py:7:MAX_TOKENS=4096", "app/.env.example:DB_PASSWORD=change-me-please1",
    "app/.env:PORT=8080", "docs-2024-05-guide.md-3-set DB_PASSWORD first", "Binary file app/.env matches", "app/.env",
    "src/.env-2024-example:3:DB_PASSWORD=" + SECRET, "src/.env-example:3:db_password=" + SECRET, "docs/.env-setup.md:3:db_password=" + SECRET,
    "src/.env-2024-example-1-DB_PASSWORD=" + SECRET, "docs/.env-setup.md-DB_PASSWORD=" + SECRET, "docs/.env-setup.md-7-DB_PASSWORD=" + SECRET,
    "my-app/.env-2024-example\x1b[m\x1b[36m-\x1b[m2\x1b[36m-\x1b[mDB_PASSWORD=" + SECRET, "app/.env-files/notes:3:db_password=" + SECRET,
])
def test_other_lines_stay_as_they_are(line):
    assert redact_terminal_output(line, "grep -rn PASSWORD .") == line


@pytest.mark.parametrize("command", ["cat notes.txt", "cat docs/rg/notes.txt", "cat /srv/grep/notes.txt", "cat my-rg", "cat rg notes.txt",
                                     "cat docs.txt # rg examples", "sudo cat docs.txt # rg examples"])
def test_only_a_search_is_read_by_file_names(command):
    text = "app/.env:12: api_token=" + SECRET + " is documented here"
    assert redact_terminal_output(text, command) == text


def test_the_setting_that_turns_masking_off_applies(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    line = "app/.env:DB_PASSWORD=" + SECRET
    assert redact_terminal_output(line, "grep -r PASSWORD .") == line
