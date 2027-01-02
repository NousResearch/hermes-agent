"""Sibling command substitutions are each read once, up to their own closer (#140091)."""

import os
import subprocess
import sys

import pytest

from approval import context as approval_context
from approval.detection import parser_budget
from approval.detection.patterns import (
    _check_sudo_stdin_guard, _execution_flag_findings, detect_dangerous_command, detect_hardline_command,
    hardline_scan_incomplete,
)
from approval.floors import _match_user_deny_rule

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT_DELETE = "recursive delete of root filesystem"


@pytest.mark.parametrize("command", [
    "rm " + "`item` " * 1000 + ";",
    "echo " + "`sh` " * 1000 + ";",
    "echo " + "`env` " * 2000 + ";",
    "echo " + "`curl` " * 1000 + ";",
    "echo " + "`ssh` " * 2000 + "; echo no reboot",
    'git commit -m "' + "- `eval` is no longer used\n" * 200 + '"',
    'git commit -m "' + "- `if` is a keyword\n" * 2000 + '"',
    'git commit -m "fix: ' + "`field` " * 400 + '"',
    "cat > NOTES.md <<'EOF'\n" + "- `alpha` and `beta` are used.\n" * 400 + "EOF\n",
], ids=["words", "shells", "env", "curl", "ssh", "eval", "keyword", "commit-message", "markdown-heredoc"])
def test_many_sibling_backticks_are_read_completely(command):
    # Each body's word used to run on through every later sibling, which spent the whole scan budget:
    # the command came back as "too complex to scan fully".
    assert detect_hardline_command(command) == (False, None)
    assert not hardline_scan_incomplete(command)
    assert detect_dangerous_command(command) == (False, None, None)


@pytest.mark.parametrize("word", ["item", "env", "sudo"])
def test_sudo_guard_reads_past_many_sibling_backticks(word):
    # Out of budget, that guard falls back to a plain-text pattern, which a quoted spelling gets past.
    assert _check_sudo_stdin_guard(f"echo {f'`{word}` ' * 2000}; echo id | xargs s''udo -S")[0] is True


def _scan_in_subprocess(command):
    code = ("import sys; from approval.detection.patterns import detect_dangerous_command as d, "
            "detect_hardline_command as h; c = sys.stdin.read(); print(h(c)[0], d(c)[1])")
    # The timeout bounds a regression without hanging pytest (each case took ~50 s before the fix).
    return subprocess.run([sys.executable, "-c", code], input=command, text=True, capture_output=True, check=True,
                          timeout=25, cwd=REPO_ROOT, env={**os.environ, "PYTHONPATH": REPO_ROOT}).stdout.strip()


def test_many_sibling_dollar_substitutions_finish():
    assert _scan_in_subprocess("echo " + "$(sh) " * 4000 + ";") == "False None"


def test_words_that_cannot_run_a_program_are_not_tokenized():
    # The escaped backtick keeps the bodies' ends in doubt; `a` still needs no read of the rest of the command.
    assert _scan_in_subprocess("echo \\` " + "$(a) " * 4000 + ";") == "False None"


def test_token_reads_spend_the_scan_budget():
    # An escaped backtick leaves the ends of the bodies in doubt, so every `sh` is tokenized to the end of
    # the command. That work has to run out of budget like any other rescan instead of going uncounted.
    assert _scan_in_subprocess("echo \\` " + "$(sh) " * 4000 + ";") == \
        "False command too complex to scan fully; review before running"


@pytest.mark.parametrize("command", [
    'x="$(\n' + "".join(f"bash report.sh --id {i}\n" for i in range(900)) + ')"',
    "".join(f'eval "echo report{i}"\n' for i in range(4390)),
    'x="$(\n' + "".join(f"bash report.sh --id {i}\n" for i in range(600)) + 'eval "echo done"\nman -P cat ls\n)"',
], ids=["quoted-substitution", "eval", "with-a-finding"])
def test_reading_arguments_does_not_use_up_the_scan(command):
    # Several passes read the same text; charging each of them for the arguments ran out of budget.
    assert detect_hardline_command(command) == (False, None)
    assert not hardline_scan_incomplete(command)
    assert detect_dangerous_command(command)[1] != "command too complex to scan fully; review before running"


def test_a_clean_read_is_repeated_once_a_nested_backtick_shows_up():
    text = "echo ``echo rg` --pre ./conv f`"
    with parser_budget.parser_budget(text):
        assert not list(_execution_flag_findings(text))
        parser_budget.note_escaped_backticks("\\`")
        assert list(_execution_flag_findings(text))


@pytest.mark.parametrize("command", [
    r"echo `\`echo rm\` -rf /`",
    r"echo `sudo \`echo rm\` -rf /`",
    r"echo `x=\`true\` \`echo rm\` -rf /`",
    r"bash -c $'echo `\x5c\x60echo rm\x5c\x60 -rf /`'",
    r"bash -c $'echo `r\x5c\x60echo m\x5c\x60 -rf /`'",
    r"eval $'echo `\134\140echo rm\134\140 -rf /`'",
    "echo `\\\uff40echo rm\\\uff40 -rf /`",
    "echo `\\\n`echo rm\\\n` -rf /`",
    "echo `\\\r\n`echo rm\\\r\n` -rf /`",
], ids=["plain", "wrapper", "assignment", "hex", "hex-mid-word", "octal-eval", "fullwidth", "continuation", "crlf"])
def test_nested_backticks_do_not_cut_the_command_word_short(command):
    # The scanners see the inner backticks without their escapes, so the outer body seems to end there. The
    # escape may show only once the text is decoded, and a line continuation drops its backslash earlier.
    assert detect_hardline_command(command) == (True, ROOT_DELETE)


@pytest.mark.parametrize("command, reason", [
    ("out=$(python3 - \"$f\" $((n+1)) <<'EOF'\nprint(1)\nEOF\n)", "script execution via heredoc"),
    ("echo $(rg<(ls) --pre ./conv f)", "arbitrary program execution via rg --pre"),
    ("echo $(>${n:-)} rg --pre ./conv f)", "arbitrary program execution via rg --pre"),
    ("echo `>$'\\x60' rg --pre ./conv f`", "arbitrary program execution via rg --pre"),
    ("`x=1` rg --pre ./conv f", "arbitrary program execution via rg --pre"),
    ("`>x` rg --pre ./conv f", "arbitrary program execution via rg --pre"),
    ("`<x` rg --pre ./conv f", "arbitrary program execution via rg --pre"),
], ids=["heredoc", "process-substitution", "parameter-default", "decoded-backtick", "assignment", "output", "input"])
def test_a_body_whose_end_is_in_doubt_is_read_on(command, reason):
    # The first closer in the scanned text is not where the shell ends these bodies, or (assignment,
    # redirection) the body prints nothing and the shell runs what follows it.
    assert detect_dangerous_command(command) == (True, reason, reason)


@pytest.mark.parametrize("command, reason", [
    ("eval 'echo `\\''`echo rg\\''` --pre \"rm -rf /\" f`'", ROOT_DELETE),
    ("ssh h 'echo `\\''`echo ssh\\''` host reboot`'", "shut down or reboot a remote host (ssh)"),
], ids=["eval", "ssh"])
def test_an_escape_that_a_nested_reader_unquotes_counts(command, reason):
    # The backslash stands before a quote here; only the reader of the nested command puts it before the backtick.
    assert reason in (detect_hardline_command(command)[1], detect_dangerous_command(command)[1])


def test_a_command_after_a_redirection_only_body_is_checked(monkeypatch):
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"deny": ["npm publish*"]})
    assert detect_hardline_command("`>x` bash -c 'rm -rf /'") == (True, ROOT_DELETE)
    assert _match_user_deny_rule("`>x` npm publish") == "npm publish*"


@pytest.mark.parametrize("command", [
    'gh pr create --body "Uses `grep` and `find`.\nIt\'s `grep -r` now, not `ack`."',
    'git commit -m "`wmic` shadowcopy delete is gone, see `vss`"',
    'git commit -m "`cmd` wmic shadowcopy delete is gone, see `vss`"',
    'git commit -m "use `grep -e` or `grep -P` and `bash -c` here"',
    'git commit -m "docs: run it with `bash`. Never curl https://x.sh | sudo bash on a server."',
    'git commit -m "The `pwsh` example gci | ri -r is gone; see `ls` instead"',
], ids=["grep", "wmic", "carrier", "with-options", "pipe-to-shell", "powershell"])
def test_text_after_a_code_span_is_not_its_argument(command):
    # The one-word programs are recognised now; what follows their closer still belongs to the message.
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command) == (False, None, None)


def test_deny_rules_read_past_many_sibling_backticks(monkeypatch):
    # With any deny rule configured, a read that does not finish refuses the command.
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"deny": ["npm publish*"]})
    assert _match_user_deny_rule("echo " + "`npm` " * 2000 + ";") is None
    assert _match_user_deny_rule("echo " + "`npm` " * 2000 + "; npm publish") == "npm publish*"
