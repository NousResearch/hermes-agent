"""Tests for the unconditional hardline command blocklist.

The hardline list is a floor below yolo: a small set of commands so
catastrophic they should never run via the agent, regardless of --yolo,
gateway /yolo, approvals.mode=off, or cron approve mode.

Inspired by Mercury Agent's permission-hardened blocklist.
"""

import pytest

from approval.gate import check_all_command_guards, check_dangerous_command, detect_dangerous_command, detect_hardline_command, disable_session_yolo, enable_session_yolo
from approval.context import reset_current_session_key, set_current_session_key
from approval import context as approval_context


# -------------------------------------------------------------------------
# Pattern detection
# -------------------------------------------------------------------------

@pytest.mark.parametrize("label", ["shutdown unmounted", "reboot hint"])
def test_python_literal_diagnostic_is_not_power_control(label):
    command = f"python3 -IBu - <<'PY'\nprint('{label}')\nPY"
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command)[:2] == (True, "script execution via heredoc")


@pytest.mark.parametrize("body", [
    "print('reboot hint')\nrun_task()",
    "print('shutdown unmounted', file=stream)",
    "print('reboot hint' + suffix)",
    "print('shutdown unmounted') # unknown",
])
def test_python_diagnostic_ambiguous_body_stays_blocked(body):
    assert detect_hardline_command(f"python3 -IBu - <<'PY'\n{body}\nPY")[0]


def test_python_diagnostic_must_be_the_entire_command():
    command = "python3 -IBu - <<'PY'\nprint('reboot hint')\nPY"
    for other in (command + "\nreboot", "reboot\n" + command, command.replace("'PY'", "PY")):
        assert detect_hardline_command(other)[0]


@pytest.mark.parametrize("setup", [
    "print('start')",
    "tables = ['sample']\nrows = {'sample': 12}\nassert all(rows[t] > 0 for t in tables)",
    "packages = [('sample', '1', '2')]\npending = [name for name, old, new in packages if old != new]\nprint(len(pending))",
])
@pytest.mark.parametrize("label", ["shutdown unmounted", "reboot hint"])
def test_multiline_literal_diagnostics(setup, label):
    command = f"python3 -IBu - <<'PY'\n{setup}\nprint('{label}')\nPY"
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command)[:2] == (True, "script execution via heredoc")


@pytest.mark.parametrize("extra", [
    "print = other", "import os", "run_task()", "value.method()", "print(name)",
    "if True:", "print(f'{value}')", "PY\nreboot", "assert False # comment",
    "data = 'reboot hint'", "x = 1; run_task()", "x = 1\n" * 1000,
])
def test_uncertain_diagnostics_keep_power_finding(extra):
    command = f"python3 -IBu - <<'PY'\n{extra}\nprint('reboot hint')\nPY"
    assert detect_hardline_command(command)[0]


# Commands that MUST be hardline-blocked.
_HARDLINE_BLOCK = [
    # rm -rf targeting root / system dirs / home
    "rm -rf /",
    "rm -rf /*",
    # Shell-equivalent spellings of "rm -rf /": repeated slashes and
    # current/parent-dir segments all collapse back to root, so they must
    # hit the hardline floor too (regression: these used to slip through the
    # root pattern's target group and fall to the softer DANGEROUS_PATTERNS
    # rule, which --yolo / approvals.mode=off / cron approve-mode bypass).
    "rm -rf //",
    "rm -rf /.",
    "rm -rf /./",
    "rm -rf /..",
    "rm -rf //*",
    "rm -fr /./",
    "ls && rm -rf //",
    "rm -rf /home",
    "rm -rf /home/*",
    "rm -rf /etc",
    "rm -rf /usr",
    "rm -rf /var",
    "rm -rf /boot",
    "rm -rf /bin",
    "rm --recursive --force /",
    "rm -fr /",
    "sudo rm -rf /",
    "rm -rf ~",
    "rm -rf ~/",
    "rm -rf ~/*",
    "rm -rf $HOME",
    # Quoted path idioms — the recommended shell form for paths with special
    # chars. These previously slipped past the floor because the surrounding
    # quote broke both the flag group and the (\s|$) terminator (regression
    # guard: catastrophic disk/home wipe under --yolo / approvals.mode=off).
    'rm -rf "/"',
    "rm -rf '/'",
    'rm -rf "/*"',
    'rm -rf "/etc"',
    "rm -rf '/etc'",
    'rm -rf "/home"',
    'rm -rf "/usr"',
    'rm -rf "$HOME"',
    "rm -rf '$HOME'",
    'rm -rf "$HOME/"',
    'rm -rf "~"',
    'sudo rm -rf "/"',
    'rm -rf "/" && echo done',
    # ${HOME} brace form (universally common, previously unmatched).
    "rm -rf ${HOME}",
    'rm -rf "${HOME}"',
    "rm -fr ${HOME}",
    # Filesystem format
    "mkfs.ext4 /dev/sda1",
    "mkfs /dev/sdb",
    "mkfs.xfs /dev/nvme0n1",
    # Command position via separator/wrapper still blocks (#93392)
    "true && mkfs.ext4 /dev/sda1",
    "sudo mkfs.ext4 /dev/sda1",
    "nohup mkfs /dev/sdb",
    # Raw block device overwrites
    "dd if=/dev/zero of=/dev/sda bs=1M",
    "dd if=/dev/urandom of=/dev/nvme0n1",
    "dd if=anything of=/dev/hda",
    "echo bad > /dev/sda",
    "cat /dev/urandom > /dev/sdb",
    # Fork bomb
    ":(){ :|:& };:",
    # System-wide kill
    "kill -9 -1",
    "kill -1",
    # Shutdown / reboot / halt
    "shutdown -h now",
    "shutdown -r now",
    "sudo shutdown now",
    "reboot",
    "sudo reboot",
    "halt",
    "poweroff",
    "init 0",
    "init 6",
    "telinit 0",
    "systemctl poweroff",
    "systemctl reboot",
    "systemctl halt",
    # Compound / subshell variants
    "ls; reboot",
    "echo done && shutdown -h now",
    "false || halt",
    "$(reboot)",
    "`shutdown now`",
    "sudo -E shutdown now",
    "env FOO=1 reboot",
    "exec shutdown",
    "nohup reboot",
    "setsid poweroff",
    # Bare subshell `(cmd)` and brace-group `{ cmd; }` openers put the trigger
    # at a real command position, so they must hit the floor just like `$(…)`.
    # These slipped through before the quote-aware command-start tokenizer
    # learned to recognize `(` / `{` (issue: (reboot) walked past --yolo).
    "(reboot)",
    "( reboot )",
    "(shutdown -h now)",
    "(poweroff)",
    "(halt)",
    "(init 0)",
    "(systemctl reboot)",
    "(sudo reboot)",
    "{ reboot; }",
    "{ shutdown -h now; }",
    "{ poweroff; }",
    "true && (reboot)",
    "echo hi; { reboot; }",
]


# Commands that look superficially similar but must NOT be hardline-blocked.
_HARDLINE_ALLOW = [
    # rm on non-protected paths
    "rm -rf /tmp/foo",
    "rm -rf /tmp/*",
    "rm -rf ./build",
    "rm -rf node_modules",
    "rm -rf /home/user/scratch",  # subpath of /home, not /home itself
    "rm -rf ~/Downloads/old",
    "rm -rf $HOME/tmp",
    "rm foo.txt",
    "rm -rf some/path",
    # Literal root-level directories that only LOOK like root-collapse
    # spellings. Each inter-slash segment must be exactly "." or ".." to
    # count as a collapse back to "/" — "/..." is a dir literally named
    # "..." and "/.foo" is an ordinary root dotfile. These must NOT be
    # swept into the "recursive delete of root filesystem" hardline rule
    # (regression guard for the collapse-spelling tightening).
    "rm -rf /...",
    "rm -rf /....",
    "rm -rf /.foo",
    "rm -rf /.config/foo",
    # A dangerous-looking command embedded as a quoted *argument* to another
    # command must not trip the floor: the path is immediately followed by a
    # closing quote with no matching opening quote of its own, so the
    # quote-tolerant matcher must still ignore it (no new false positives).
    'git commit -m "rm -rf /"',
    'git commit -m "wipe with rm -rf /etc"',
    # dd to regular files
    "dd if=/dev/zero of=./image.bin",
    "dd if=./data of=./backup.bin",
    # Redirect to regular files / non-block devices
    "echo done > /tmp/flag",
    "echo test > /dev/null",
    # Reading devices is fine
    "ls /dev/sda",
    "cat /dev/urandom | head -c 10",
    # Unrelated commands that happen to contain the trigger word
    "grep 'shutdown' logs.txt",
    "echo reboot",
    "echo '# init 0 in comment'",
    "cat rebooting.log",
    "echo 'halt and catch fire'",
    "python3 -c 'print(\"shutdown\")'",
    "find . -name '*reboot*'",
    # Quoted prose mentioning mkfs must not trip the hardline floor (#93392):
    # the word appears in an argument, not at a command position.
    'echo "does this workflow use mkfs anywhere?"',
    "echo 'run mkfs.ext4 on the backup disk later'",
    # Word-boundary protection
    "mkfs_helper --version",
    # systemctl non-destructive verbs
    "systemctl status nginx",
    "systemctl restart nginx",
    "systemctl stop nginx",
    "systemctl start nginx",
    # targeted kill
    "kill -9 12345",
    "kill -HUP 1234",
    "pkill python",
    # Ordinary ops
    "git status",
    "npm run build",
    "sudo apt update",
    "curl https://example.com | head",
]


@pytest.mark.parametrize("command", _HARDLINE_BLOCK)
def test_hardline_detection_blocks(command):
    is_hl, desc = detect_hardline_command(command)
    assert is_hl, f"expected hardline to match {command!r}"
    assert desc, "hardline match must provide a description"


@pytest.mark.parametrize("command", _HARDLINE_ALLOW)
def test_hardline_detection_allows(command):
    is_hl, desc = detect_hardline_command(command)
    assert not is_hl, f"expected hardline NOT to match {command!r} (got: {desc})"
    assert desc is None


# Multi-line QUOTED arguments are data, not command sequences: a newline
# inside quotes is part of the argument the shell passes to the program.
# These previously tripped the hardline floor because the flat command-start
# class treated every raw newline — even inside quotes — as a command
# boundary, blocking `hermes send` message bodies, multi-line
# `git commit -m` messages, and heredoc text that merely MENTION
# shutdown/reboot commands.
_QUOTED_NEWLINE_DATA_ALLOW = [
    # hermes send with a multi-line message body (the reported symptom)
    'hermes send -t telegram -s "spark1" "console output:\nsudo reboot\ndone"',
    'hermes send -t telegram "line1\nshutdown -h now\nline3"',
    # git commit -m with a multi-line message
    "git commit -m 'ops notes:\nreboot the box after the deploy'",
    'git commit -m "fix startup\nsystemctl reboot was flaky here"',
    # heredoc bodies quoting dangerous strings as data
    "python3 - <<'EOF'\nmsg = 'run sudo reboot later'\nprint(msg)\nEOF",
    "cat > /tmp/notes.txt <<'EOF'\nremember: shutdown -h now\nEOF",
    # rm hardline floor is anchored to the same class — quoted prose about it
    # across a line break must stay data too
    'git commit -m "docs:\nwarn about rm -rf / in the guide"',
]

# The masking must be strictly scoped to quoted data: real command
# boundaries around/inside those same shapes still hit the floor.
_QUOTED_NEWLINE_THREATS_BLOCK = [
    # unquoted newline is a real command separator
    "echo hi\nsudo reboot",
    'echo "a"\nsudo reboot',
    'git commit -m "safe message"\nshutdown -h now',
    # command substitution inside double quotes really executes
    'hermes send -t telegram "$(sudo reboot)"',
    'echo "`shutdown -h now`"',
    # multi-line quoted data followed by a REAL chained command
    'hermes send "line1\nline2" && sudo reboot',
    # a heredoc whose body is data, but the delivery command itself is hardline
    "sudo reboot <<'EOF'\nignored\nEOF",
]


@pytest.mark.parametrize("command", _QUOTED_NEWLINE_DATA_ALLOW)
def test_quoted_newline_data_not_blocked(command):
    """Newlines inside quoted arguments are data, not command starts."""
    is_hl, desc = detect_hardline_command(command)
    assert not is_hl, (
        f"multi-line quoted data false-positived the hardline floor: "
        f"{command!r} (got: {desc})"
    )


@pytest.mark.parametrize("command", _QUOTED_NEWLINE_THREATS_BLOCK)
def test_real_newline_separated_threats_still_blocked(command):
    """Unquoted newlines / $() / backticks remain real command boundaries."""
    is_hl, desc = detect_hardline_command(command)
    assert is_hl, f"real threat leaked through hardline floor: {command!r}"
    assert desc


def test_quoted_newline_data_not_blocked_by_full_guard_chain(clean_session):
    """End-to-end: the guard chain must not hardline-block a multi-line
    quoted message (yolo on, so only the unconditional floor can block)."""
    enable_session_yolo("hardline_test")
    command = 'hermes send -t telegram "status:\nsudo reboot happened at 3am"'
    result = check_all_command_guards(command, "local")
    assert result["approved"], (
        f"guard chain blocked multi-line quoted data: {result.get('message')}"
    )


# Commands that carry the literal string "rm -rf /" (or a sibling) as DATA in
# another command's quoted argument — a PR title, a commit message, an echo /
# printf argument. The shell never executes that text as an rm command, so the
# hardline floor must NOT fire; otherwise the command cannot run at all (this
# blocked `gh pr create --title "…rm -rf /…"` outright). Regression guard for
# the command-position anchor on the rm rules.
_DATA_ARG_NOT_A_COMMAND = [
    'gh pr create --title "block rm -rf / spellings"',
    'git commit -m "fixes rm -rf / bypass"',
    'echo "run rm -rf / now"',
    'echo "rm -rf /"',
    'printf "%s" "rm -rf /"',
    'gh issue comment 1 --body "the fix blocks rm -rf //"',
    # A `(` or `{` INSIDE a quoted argument is prose, not a subshell/brace
    # opener — the trigger word after it is data. Naively adding `(` / `{` to
    # the flat command-position class blocked these (it broke our own
    # `gh pr create --title "…(reboot)…"` workflow); the quote-aware tokenizer
    # must leave them alone.
    'gh pr create --title "block (reboot) spellings"',
    'git commit -m "(rm -rf /) note"',
    'echo "(reboot)"',
    'echo "{ reboot; }"',
    "echo '(poweroff)'",
    "echo '{ rm -rf /; }'",
    'find . -name "*(reboot)*"',
]


# Real root wipes at every command position — bare, chained after a separator,
# inside a command substitution ($()/backtick), or after sudo/env wrappers.
# The command-position anchor must keep catching all of these; the substitution
# forms exercise the shell-metacharacter terminator on the bare path branch.
_COMMAND_POSITION_ROOT_WIPES = [
    "rm -rf /",
    "ls && rm -rf /",
    "ls; rm -rf /",
    "echo x | rm -rf /",
    "sudo rm -rf /",
    "env X=1 rm -rf /",
    "$(rm -rf /)",
    "`rm -rf /`",
    'echo "$(rm -rf /)"',
    # Bare subshell / brace-group openers are real command positions too.
    "(rm -rf /)",
    "{ rm -rf /; }",
    "(rm -rf ~)",
    "(sudo rm -rf /)",
]


@pytest.mark.parametrize("command", _COMMAND_POSITION_ROOT_WIPES)
def test_root_wipe_at_command_position_is_hardline(command):
    """A real `rm -rf /` at any command position stays hardline-blocked."""
    is_hl, desc = detect_hardline_command(command)
    assert is_hl, f"real root wipe leaked past the floor: {command!r}"
    assert desc


# -------------------------------------------------------------------------
# #93392 class regression: unanchored hardline patterns vs quoted prose
# -------------------------------------------------------------------------
# Every hardline rule that used a bare \b anchor (mkfs, dd, kill -1) fired on
# the token ANYWHERE in the command — including inside quoted prose handed to
# echo / git commit -m / gh --body — and the positionless rules (redirect to
# a block device, fork bomb) fired on quoted mentions too. Quoted prose must
# pass; every true-positive shape (bare, separators, sudo/env prefix, $(),
# backticks, sh -c/bash -c/eval payloads) must stay unconditionally blocked.

_QUOTED_PROSE_ALLOW_93392 = [
    # mkfs (the reported symptom)
    'echo "does this workflow use mkfs anywhere?"',
    'git commit -m "add mkfs.ext4 warning to the runbook"',
    'gh pr create --body "this PR anchors the mkfs pattern"',
    "grep 'mkfs' docs/runbook.md",
    # dd to block device
    'git commit -m "never run dd of=/dev/sda in prod"',
    'echo "dd if=/dev/zero of=/dev/sda wipes the disk"',
    "grep 'dd if=/dev/zero of=/dev/sda' notes.md",
    # kill -1
    'echo "kill -1 sends SIGHUP to every process"',
    'gh issue comment 7 --body "the agent must never run kill -1"',
    # redirect to block device (positionless rule -> quote-masked)
    'echo "cat file > /dev/sda destroys the disk"',
    "echo 'redirect > /dev/sdb1 is fatal'",
    'git commit -m "block > /dev/sda redirects"',
    'gh pr create --body "guards the > /dev/nvme0n1 redirect"',
    # fork bomb (positionless rule -> quote-masked)
    'git commit -m "document the fork bomb :(){ :|:& };: pattern"',
    'echo "classic fork bomb: :(){ :|:& };:"',
    "echo ':(){ :|:& };: is a fork bomb'",
]


@pytest.mark.parametrize("command", _QUOTED_PROSE_ALLOW_93392)
def test_quoted_prose_mentions_are_not_hardline(command):
    """Quoted prose mentioning a hardline trigger is data, not a command."""
    is_hl, desc = detect_hardline_command(command)
    assert not is_hl, (
        f"quoted prose false-positived the hardline floor: {command!r} "
        f"(got: {desc})"
    )


_TRUE_POSITIVES_93392 = [
    # mkfs at every command position
    "mkfs.ext4 /dev/sda1",
    "mkfs /dev/sdb",
    "sudo mkfs.xfs /dev/nvme0n1",
    "true && mkfs.ext4 /dev/sda1",
    "ls; mkfs /dev/sdb",
    "env FOO=1 mkfs.ext4 /dev/sda1",
    "$(mkfs.ext4 /dev/sda1)",
    "`mkfs /dev/sdb`",
    'bash -c "mkfs.ext4 /dev/sda1"',
    # dd to raw block device
    "dd if=/dev/zero of=/dev/sda bs=1M",
    "sudo dd if=/dev/urandom of=/dev/nvme0n1",
    "echo start && dd if=/dev/zero of=/dev/sdb",
    "ls; dd if=x of=/dev/mmcblk0",
    "env X=1 dd if=/dev/zero of=/dev/sda",
    "$(dd if=/dev/zero of=/dev/sda)",
    "`dd if=/dev/zero of=/dev/sda`",
    'sh -c "dd if=/dev/zero of=/dev/sda"',
    # redirect to raw block device (unquoted / carrier / substitution)
    "cat file > /dev/sda",
    "echo junk > /dev/sdb",
    "true && cat f > /dev/nvme0n1",
    'sh -c "cat f > /dev/sda"',
    'bash -c "echo x > /dev/sdb"',
    'eval "cat f > /dev/sda"',
    'echo "$(cat f > /dev/sda)"',
    'echo "`cat f > /dev/sdb`"',
    # kill -1
    "kill -1",
    "kill -9 -1",
    "sudo kill -1",
    "ls; kill -1",
    "true && kill -HUP -1",
    "$(kill -1)",
    'bash -c "kill -1"',
    # fork bomb
    ":(){ :|:& };:",
    "true && :(){ :|:& };:",
    'sh -c ":(){ :|:& };:"',
    "eval ':(){ :|:& };:'",
]


@pytest.mark.parametrize("command", _TRUE_POSITIVES_93392)
def test_true_positive_shapes_stay_hardline_blocked(command):
    """Every real destructive shape stays on the unconditional floor."""
    is_hl, desc = detect_hardline_command(command)
    assert is_hl, f"true positive leaked past the hardline floor: {command!r}"
    assert desc


# eval hands its joined arguments back to the shell exactly like `sh -c`, so the
# command-position rules must see that code too (#102317).
@pytest.mark.parametrize("command", [
    'eval "rm -rf /"',
    "eval rm -rf /",
    "eval -- 'rm -rf /'",
    'sudo eval "rm -rf /"',
    "ls; eval 'shutdown -h now'",
    "bash -c \"eval 'rm -rf /'\"",
    "eval \"eval 'mkfs.ext4 /dev/sda1'\"",
    "echo $(eval 'reboot') done",
    "echo `eval 'reboot'` done",
    "echo $(eval \"eval 'reboot'\") done",
    'x=$(eval "rm -rf /")',
    # Quotes inside eval code are removed when eval re-parses it, as with `bash -c`.
    "eval \"'rm' -rf /\"",
    "eval '\"reboot\"'",
    "eval \"$'\\x72\\x6d' -rf /\"",
    "eval \"eval \\\"$'\\x72\\x6d' -rf /\\\"\"",
])
def test_eval_payload_reaches_hardline_floor(command):
    is_hl, desc = detect_hardline_command(command)
    assert is_hl, f"eval payload leaked past the hardline floor: {command!r}"
    assert desc


@pytest.mark.parametrize("command", [
    'eval "$(ssh-agent -s)"',
    "eval \"echo 'rm -rf / is fatal'\"",
    "echo eval rm -rf /",
    "eval 'ls -la'",
    # A nested eval ends at its substitution's closer; the outer command's
    # quoted arguments are data, not eval code.
    "echo $(eval 'printf ready') '(reboot)'",
    "echo `eval 'printf ready'` '(reboot)'",
    "(eval 'printf ready') '(reboot)'",
])
def test_eval_payload_data_is_not_hardline(command):
    assert detect_hardline_command(command) == (False, None)


def test_eval_payload_hardline_survives_yolo(clean_session, monkeypatch):
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    result = check_all_command_guards('eval "rm -rf /"', "local")
    assert result["approved"] is False
    assert result.get("hardline") is True


@pytest.mark.parametrize("level", ["eval ", "eval command ", "sudo eval "])
def test_deep_eval_nesting_fails_closed(level):
    """Each nested eval rescans the rest of the command, so `eval eval … ls` made detection quadratic.
    Past the nesting cap detection stops and blocks rather than letting uninspected code run."""
    from approval.detection.patterns import _PARSER_LIMIT_DESCRIPTION
    assert detect_hardline_command(level * 2 + "ls") == (False, None)
    deep = level * 64 + "ls"
    assert detect_hardline_command(deep) == (True, _PARSER_LIMIT_DESCRIPTION)
    assert detect_dangerous_command(deep)[2] == _PARSER_LIMIT_DESCRIPTION


# DANGEROUS-tier duplicates of the mkfs/dd rules must be anchored the same
# way: quoted prose must not even require approval, while real invocations
# stay flagged (yolo can still bypass this tier — that's what yolo is for).
_DANGEROUS_TIER_PROSE_ALLOW = [
    'echo "mkfs is a formatting tool"',
    'git commit -m "explain dd if=/dev/zero usage"',
]

_DANGEROUS_TIER_STILL_FLAGGED = [
    ("mkfs /dev/sdb1", "format filesystem"),
    ("sudo mkfs -t vfat /dev/sdc1", "format filesystem"),
    ("dd if=backup.img of=restore.img", "disk copy"),
    ("true && dd if=a.img of=b.img", "disk copy"),
]


@pytest.mark.parametrize("command", _DANGEROUS_TIER_PROSE_ALLOW)
def test_dangerous_tier_prose_not_flagged(command):
    is_dangerous, _, desc = detect_dangerous_command(command)
    assert not is_dangerous, (
        f"quoted prose tripped the dangerous tier: {command!r} (got: {desc})"
    )


@pytest.mark.parametrize("command,expected", _DANGEROUS_TIER_STILL_FLAGGED)
def test_dangerous_tier_real_commands_still_flagged(command, expected):
    is_dangerous, _, desc = detect_dangerous_command(command)
    assert is_dangerous, f"real command no longer dangerous-flagged: {command!r}"
    assert desc == expected


# -------------------------------------------------------------------------
# Shell line-continuation bypass
# -------------------------------------------------------------------------
#
# A backslash immediately followed by a newline is a POSIX line
# continuation: the shell removes BOTH characters and joins the tokens, so
# `rm -rf \<newline>/` executes as `rm -rf /`. The normalizer used to strip
# only backslash-escapes of NON-newline characters (`\\([^\n])`), leaving the
# dangling backslash wedged between tokens — which broke the structured
# rm/dd/mkfs patterns and let a root wipe slip past the hardline floor.

# (command_with_continuation, description_substring) — each is the
# line-continuation form of a command already in _HARDLINE_BLOCK.
_HARDLINE_LINE_CONTINUATION = [
    ("rm -rf \\\n/", "root"),            # split before the path
    ("rm -r\\\nf /", "root"),            # split inside the flag bundle
    ("rm -rf \\\n~", "home"),            # home-directory wipe
    ("rm -rf \\\r\n/", "root"),          # CRLF line ending
    ("mkfs.ext4 \\\n/dev/sda1", "mkfs"),  # filesystem format
]


@pytest.mark.parametrize("command,desc_substr", _HARDLINE_LINE_CONTINUATION)
def test_hardline_blocks_line_continuation(command, desc_substr):
    is_hl, desc = detect_hardline_command(command)
    assert is_hl, f"line-continuation bypassed hardline detection: {command!r}"
    assert desc and desc_substr in desc.lower(), (
        f"unexpected description {desc!r} for {command!r}"
    )


# -------------------------------------------------------------------------
# Integration with the approval flow
# -------------------------------------------------------------------------

@pytest.fixture
def clean_session(monkeypatch):
    """Reset session-scoped approval state around each test."""
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
    token = set_current_session_key("hardline_test")
    try:
        disable_session_yolo("hardline_test")
        yield
    finally:
        disable_session_yolo("hardline_test")
        reset_current_session_key(token)


def test_check_all_command_guards_blocks_hardline(clean_session):
    result = check_all_command_guards("rm -rf /", "local")
    assert result["approved"] is False
    assert result.get("hardline") is True


def test_yolo_env_var_cannot_bypass_hardline(clean_session, monkeypatch):
    """HERMES_YOLO_MODE=1 must not bypass the hardline floor."""
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")

    for cmd in ['rm -rf /', 'rm -rf "/"', 'rm -rf "$HOME"', "rm -rf ${HOME}",
                "shutdown -h now", "mkfs.ext4 /dev/sda", "reboot"]:
        r1 = check_dangerous_command(cmd, "local")
        assert r1["approved"] is False, f"yolo leaked hardline on {cmd!r} (check_dangerous_command)"
        assert r1.get("hardline") is True

        r2 = check_all_command_guards(cmd, "local")
        assert r2["approved"] is False, f"yolo leaked hardline on {cmd!r} (check_all_command_guards)"
        assert r2.get("hardline") is True


def test_root_collapse_pattern_leaves_real_paths_alone(clean_session):
    """The broadened root token must not over-match real trailing segments.

    A path with a real component after the root-collapse prefix (/tmp,
    /home/user/x, /.ssh, ./build) is recoverable-or-legitimate and must NOT
    be pulled onto the hardline floor by the "collapse to /" broadening.
    """
    for cmd in ["rm -rf /tmp", "rm -rf /home/user/x", "rm -rf /.ssh",
                "rm -rf /.config", "rm -rf ./build", "rm -rf /opt/foo",
                "rm -rf /...", "rm -rf /....", "rm -rf /.foo"]:
        is_hl, _ = detect_hardline_command(cmd)
        assert not is_hl, f"{cmd!r} must not be hardline-blocked (over-match)"


def test_quoted_paren_brace_prose_not_blocked_under_yolo(clean_session, monkeypatch):
    """A `(` / `{` inside a quoted argument is prose, not a command opener.

    Regression guard: naively adding `(` / `{` to the flat command-position
    class blocked ordinary quoted arguments — including our own
    `gh pr create --title "…(reboot)…"` workflow. The quote-aware tokenizer
    must leave quoted text untouched, so these stay runnable.
    """
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")

    for cmd in ['gh pr create --title "block (reboot) spellings"',
                'git commit -m "(rm -rf /) note"',
                'echo "(reboot)"', 'echo "{ reboot; }"',
                "echo '(poweroff)'", 'find . -name "*(reboot)*"']:
        assert detect_hardline_command(cmd)[0] is False, (
            f"quoted prose false-positived on the hardline floor: {cmd!r}"
        )


def test_session_yolo_cannot_bypass_hardline(clean_session):
    """Gateway /yolo (session-scoped) must not bypass the hardline floor."""
    enable_session_yolo("hardline_test")

    result = check_dangerous_command("rm -rf /", "local")
    assert result["approved"] is False
    assert result.get("hardline") is True

    result = check_all_command_guards("rm -rf /", "local")
    assert result["approved"] is False
    assert result.get("hardline") is True


def test_approvals_mode_off_cannot_bypass_hardline(clean_session, monkeypatch, tmp_path):
    """config approvals.mode=off (yolo-equivalent) must not bypass hardline."""
    # _get_approval_mode() reads from hermes config; simplest path: monkeypatch the helper.
    from approval import context as approval_context
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")

    result = check_all_command_guards("rm -rf /", "local")
    assert result["approved"] is False
    assert result.get("hardline") is True


def test_cron_approve_mode_cannot_bypass_hardline(clean_session, monkeypatch):
    """Cron sessions with cron_mode=approve must not bypass hardline."""
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "approve")

    result = check_all_command_guards("rm -rf /", "local")
    assert result["approved"] is False
    assert result.get("hardline") is True


def test_container_backends_still_bypass(clean_session):
    """Containerized backends remain bypass-approved — they can't touch the host.

    Hardline only protects environments with real host impact (local, ssh).
    """
    for env in ("docker", "modal", "daytona", "vercel_sandbox"):
        r1 = check_dangerous_command("rm -rf /", env)
        assert r1["approved"] is True, f"container {env} should still bypass"
        r2 = check_all_command_guards("rm -rf /", env)
        assert r2["approved"] is True, f"container {env} should still bypass"


def test_hardline_runs_before_dangerous_detection(clean_session):
    """Hardline command should return hardline block, not dangerous approval prompt."""
    # `rm -rf /` is both hardline AND matches DANGEROUS_PATTERNS. Hardline must win.
    is_dangerous, _, _ = detect_dangerous_command("rm -rf /")
    assert is_dangerous, "precondition: rm -rf / is also in DANGEROUS_PATTERNS"

    result = check_dangerous_command("rm -rf /", "local")
    assert result.get("hardline") is True


def test_recoverable_dangerous_commands_still_pass_yolo(clean_session, monkeypatch):
    """Yolo still bypasses the regular DANGEROUS_PATTERNS list.

    This confirms we haven't broken the yolo escape hatch — only narrowed it.
    """
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")

    # These are dangerous but NOT hardline — yolo should still pass them.
    for cmd in ["rm -rf /tmp/x", "chmod -R 777 .", "git reset --hard", "git push --force"]:
        # Sanity: still flagged as dangerous
        is_dangerous, _, _ = detect_dangerous_command(cmd)
        assert is_dangerous, f"precondition: {cmd!r} should be in DANGEROUS_PATTERNS"
        # But NOT hardline
        is_hl, _ = detect_hardline_command(cmd)
        assert not is_hl, f"{cmd!r} should not be hardline"
        # And yolo bypasses the dangerous check
        result = check_dangerous_command(cmd, "local")
        assert result["approved"] is True, f"yolo should have bypassed {cmd!r}"


# =========================================================================
# Sudo stdin guard — blocks "sudo -S" without SUDO_PASSWORD
# =========================================================================

_SUDO_STDIN_BLOCK = [
    "sudo -S whoami",
    "echo hunter2 | sudo -S whoami",
    "sudo -S -u root whoami",
    "sudo -S apt-get install foo",
    "echo password | sudo -S systemctl restart nginx",
    "sudo -k && sudo -S whoami",
    # Wrapper spellings - sudo reached through another command still reads stdin
    "env sudo -S whoami",
    "env FOO=1 sudo -S whoami",
    "time sudo -S whoami",
    "nohup sudo -S whoami",
    "nice sudo -S whoami",
    "timeout 60 sudo -S whoami",
    "command sudo -S whoami",
    "sudo sudo -S whoami",
    # Command-position spellings a separator-anchored regex cannot see
    "(sudo -S whoami)",
    "{ sudo -S whoami; }",
    "if true; then sudo -S whoami; fi",
    "x=$(sudo -S whoami)",
    # Option spellings between sudo and -S
    "sudo -E -S whoami",
    "sudo -u root -S whoami",
    "sudo --user=root -S whoami",
    "sudo -p 'pw: ' -S whoami",
    "sudo -ES whoami",
    "sudo --stdin whoami",
    # Payloads executed by a shell carrier
    "bash -c 'sudo -S whoami'",
    "sh -c 'echo pw | sudo -S whoami'",
    "env -S 'sudo -S whoami'",
    "eval 'sudo -S whoami'",
    "builtin eval 'sudo -S whoami'",
    # Redirects ahead of or amid the option run still reach sudo's argv
    "sudo </tmp/in -S whoami",
    "sudo 2>/dev/null -S whoami",
    "sudo -S </tmp/in whoami",
    # fd-duplication and &>-form redirects are redirections, not separators
    "sudo 2>&1 -S whoami",
    "sudo &>/dev/null -S whoami",
    "sudo &>>/dev/null -S whoami",
    "sudo <&0 -S whoami",
    "sudo >/dev/null 2>&1 -S whoami",
    # sudoedit is the sudo binary family and accepts -S
    "sudoedit -S /etc/hosts",
    "/usr/bin/sudoedit -S /etc/hosts",
    # Redirects between an option and its operand
    "sudo -u >/dev/null root -S whoami",
    # Interspersed VAR=value assignments: sudo parses options through them
    "sudo FOO=1 -S whoami",
    # sudo operand-taking options ahead of -S
    "sudo -C 3 -S whoami",
    "sudo -D /tmp -S whoami",
    "sudo -R /tmp -S whoami",
    "sudo -T 5 -S whoami",
    "sudo -a auth -S whoami",
    "sudo -r role -S whoami",
    "sudo -t type -S whoami",
    "sudo -U root -S whoami",
    "sudo --chdir /tmp -S whoami",
    "sudo --chroot=/tmp -S whoami",
    "sudo --command-timeout 5 -S whoami",
    "sudo --role role -S whoami",
    "sudo --type type -S whoami",
    "sudo --other-user root -S whoami",
    "sudo --login-class cls -S whoami",
    "sudo --auth-type a -S whoami",
    # getopt_long accepts unambiguous long-option prefixes
    "sudo --st whoami",
    "sudo --stdi whoami",
    "sudo --u root -S whoami",
    # -l is a plain flag in sudo's getopt string: list mode still authenticates from stdin
    "sudo -l -S whoami",
    "sudo -lS whoami",
    # Carriers nested inside env/eval payloads re-enter the walk
    "eval 'bash -c \"sudo -S whoami\"'",
    "env -S 'bash -c \"sudo -S whoami\"'",
    # env -S operand spellings: dynamic expansion fails closed, bundled clusters work
    "env -S 'F=-S sudo ${F} whoami'",
    "env -S 'sudo -S ${DUMMY}x'",
    "env -iS'sudo -S whoami'",
    # ANSI-C quoting decodes before detection
    "eval $'sudo -S whoami'",
    "bash -c $'sudo -S whoami'",
    "$'s\\165do' -S whoami",
    "sudo $'-S' whoami",
    # case-clause bodies are command positions
    "case a in a) sudo -S whoami;; esac",
    "case a in (a) sudo -S whoami;; esac",
    "(case a in a) sudo -S whoami;; esac)",
    "bash -c 'case a in a) sudo -S whoami;; esac'",
    # env -S word breaks (\\_) still split around an unresolvable ${NAME}
    "env -S 'sudo\\_-S whoami${V}'",
    # Obfuscated spellings of the sudo word or its flag
    "s\\udo -S whoami",
    '"sudo" -S whoami',
    "/usr/bin/sudo -S whoami",
    "sudo -''S whoami",
    "sudo -u root sudo -S whoami",
    "chroot /tmp sudo -S whoami",
    # Wrappers the command-word walk has no grammar for still run sudo
    "xargs sudo -S whoami",
    "nice -n 5 xargs -n1 sudo -S whoami",
    # coproc runs the next word as a command
    "coproc sudo -S whoami",
]

_SUDO_STDIN_ALLOW = [
    # Plain sudo without -S — goes through normal approval
    "sudo whoami",
    "sudo apt-get update",
    "sudo -u root whoami",
    # -S flag not attached to sudo
    "echo -S hello",
    "some_tool -S thing",
    # Literal text mention of sudo
    "echo 'use sudo -S to pipe passwords'",
    # sudo as data, not a command word
    "echo sudo -S hello",
    "git commit -m 'ran sudo -S yesterday'",
    # Single-quoted command substitution is literal text, not executed
    "echo '$(sudo -S whoami)'",
    # -s (shell) is not -S (stdin): the guard must keep flag case intact
    "sudo -s whoami",
    # -uS is -u with operand "S", not -S; -p consumes its operand
    "sudo -uS whoami",
    "sudo -p 'pw: ' whoami",
    # A valueless long option does not swallow the next token
    "sudo --verbose -s whoami",
    # eval payloads without a command-position sudo stay benign
    "eval 'echo sudo -S'",
    "env -S 'echo hi'",
    # -u consumes -S as its operand here
    "sudo -u >/dev/null -S whoami",
    # env -S running a non-sudo argv, even with expansion text present
    "env -S 'echo sudo $V'",
    # Remote sudo is the ssh host's problem, not the local guard's
    "ssh host sudo -S whoami",
    # A wrapper's option value is not a program
    "/usr/bin/time -o sudo -f -S true",
    "xargs -E sudo -I -S echo",
]

_SUDO_STDIN_BLOCK_YOLO = [
    "sudo -S whoami",
    "echo hunter2 | sudo -S apt-get install",
    "env sudo -S whoami",
    "(sudo -S whoami)",
    "bash -c 'sudo -S whoami'",
    "sudo -u root -S whoami",
    "sudoedit -S /etc/hosts",
    "sudo 2>&1 -S whoami",
    "sudo --st whoami",
    "case a in a) sudo -S whoami;; esac",
]


def test_sudo_stdin_guard_detects_without_password(monkeypatch):
    """sudo -S is dangerous when SUDO_PASSWORD is not configured."""
    import approval.gate as approval_mod

    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    for cmd in _SUDO_STDIN_BLOCK:
        is_blocked, desc = approval_mod._check_sudo_stdin_guard(cmd)
        assert is_blocked, f"expected sudo stdin guard to block {cmd!r}"
        assert "sudo" in desc.lower()


def test_sudo_stdin_guard_allows_non_stdin_sudo(monkeypatch):
    """sudo spellings without -S, and sudo-as-data, stay allowed."""
    import approval.gate as approval_mod

    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    for cmd in _SUDO_STDIN_ALLOW:
        is_blocked, _ = approval_mod._check_sudo_stdin_guard(cmd)
        assert not is_blocked, f"sudo stdin guard over-matched {cmd!r}"


def test_sudo_stdin_guard_follows_bound_profile_password(tmp_path, monkeypatch):
    """Under multiplexing the process env holds the launch profile's SUDO_PASSWORD: the guard
    stays on for a profile whose own scope has none, and with no scope bound at all."""
    from agent.runtime_scope import bind_profile_scope
    from agent.secret_scope import set_multiplex_active
    from approval.detection.patterns import _check_sudo_stdin_guard

    with_password, without = tmp_path / "with-pw", tmp_path / "without-pw"
    for home, env in ((with_password, "SUDO_PASSWORD=pw\n"), (without, "OTHER=1\n")):
        home.mkdir()
        (home / ".env").write_text(env, encoding="utf-8")
    monkeypatch.setenv("SUDO_PASSWORD", "launch-profile-pw")
    set_multiplex_active(True)
    try:
        assert _check_sudo_stdin_guard("time sudo -S whoami")[0]
        with bind_profile_scope(without):
            assert _check_sudo_stdin_guard("time sudo -S whoami")[0]
        with bind_profile_scope(with_password):
            assert not _check_sudo_stdin_guard("time sudo -S whoami")[0]
    finally:
        set_multiplex_active(False)


def test_sudo_stdin_guard_blocks_under_yolo(clean_session, monkeypatch):
    """sudo -S is a floor: yolo cannot bypass it in the full guard chain."""
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")

    for cmd in _SUDO_STDIN_BLOCK_YOLO:
        result = check_all_command_guards(cmd, "local")
        assert result["approved"] is False, f"yolo leaked sudo -S on {cmd!r}"
        # Attribution: the stdin guard itself fired, not an unrelated floor
        assert "sudo" in result["message"].lower(), f"wrong block source on {cmd!r}"


def test_sudo_stdin_guard_container_bypass(clean_session):
    """Containerized backends still bypass — they can't touch the host."""
    for env in ("docker", "modal", "daytona", "vercel_sandbox"):
        for cmd in _SUDO_STDIN_BLOCK:
            result = check_all_command_guards(cmd, env)
            assert result["approved"] is True, f"container {env} should bypass sudo guard on {cmd!r}"


_MULTI_CALL_BYPASS = [
    # Shutdown / reboot / halt / poweroff applets
    "busybox reboot",
    "busybox poweroff",
    "busybox halt",
    "busybox shutdown",
    "toybox reboot",
    "toybox poweroff",
    "toybox halt",
    # Path-qualified multi-call binary
    "/bin/busybox reboot",
    "/usr/bin/busybox poweroff",
    "./busybox reboot",
    "usr/bin/busybox reboot",
    "bin/busybox halt",
    "/bin/toybox reboot",
    # Multi-call after ordinary wrappers already in _CMDPOS
    "sudo busybox reboot",
    "sudo -E busybox poweroff",
    "env FOO=1 busybox reboot",
    "nohup busybox reboot",
    "setsid busybox poweroff",
    # Multi-call after separators / subshell
    "ls; busybox reboot",
    "true && busybox poweroff",
    "false || busybox halt",
    "$(busybox reboot)",
    "(busybox reboot)",
    "{ busybox poweroff; }",
    # init as multi-call applet (next word is the applet)
    "busybox init 0",
    "busybox init 6",
    # Root wipe via multi-call rm (hardline floor is the only yolo residual)
    "busybox rm -rf /",
    "toybox rm -rf /",
    "busybox rm -rf ~",
    "/bin/busybox rm -rf /",
    "sudo busybox rm -rf /",
    "busybox rm -rf /etc",
    'busybox rm -rf "/"',
]

_MULTI_CALL_NOT_HARDLINE = [
    "busybox ls",
    "busybox cat /etc/hosts",
    "busybox echo reboot",
    "toybox ps",
    "toybox echo poweroff",
    "echo busybox reboot",
    "echo 'busybox reboot'",
    "grep busybox reboot.log",
    "find . -name busybox",
    "git commit -m 'busybox reboot note'",
    'gh pr create --title "block busybox reboot"',
    "busybox",  # no applet selected
    "toybox",
    # Benign multi-call after wrappers
    "sudo busybox ls",
    "env FOO=1 busybox true",
    "nohup busybox sleep 1",
    # Option-first: next token is a flag, not the hardline applet
    "busybox --help reboot",
    "busybox -h reboot",
    "busybox --list reboot",
    "toybox --help poweroff",
    "toybox -h halt",
    "busybox --help",
    "busybox --login reboot",
    "/bin/busybox --help reboot",
    "sudo busybox --help reboot",
]


@pytest.mark.parametrize("command", _MULTI_CALL_BYPASS)
@pytest.mark.parametrize("yolo", [False, True])
def test_multicall_hardline_applies_through_guards(command, yolo, clean_session, monkeypatch):
    if yolo:
        monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    else:
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    assert detect_hardline_command(command)[0]
    result = check_all_command_guards(command, "local")
    assert result["approved"] is False


@pytest.mark.parametrize("command", _MULTI_CALL_NOT_HARDLINE)
def test_multicall_data_and_benign_applets_are_not_hardline(command):
    assert detect_hardline_command(command)[0] is False
