"""Hardline floor: wrapped / path-qualified commands must not newly block ordinary work.

Covers carriers bounded inside a quoted substitution, sudo's no-command modes in the carrier scan,
quoted rm operands that continue past their closing quote, and literal (quoted-delimiter) heredoc
bodies copied by cat / tee.
"""
import pytest

from approval.detection.patterns import detect_hardline_command
from approval.detection.wrappers import literal_heredoc_bodies

_Q = '"'

_BLOCKED = [
    # Only the listed command is data. A separate command still runs.
    "sudo -l /usr/bin/systemctl reboot; sudo -n /usr/bin/systemctl poweroff",
    "sudo -l reboot\nreboot",
    "sudo -n -- /usr/bin/systemctl reboot",
    "sudo -ul /usr/bin/systemctl reboot",  # l is the user, not a mode
    "sudo -p -l reboot",  # -l is the prompt
    "sudo -l echo $(reboot)",
    "sudo -k /sbin/poweroff",
    # A carrier inside a double-quoted substitution: its argv ends at the `)` (#58642 review).
    "echo " + _Q + "$(su -c 'reboot')" + _Q,
    "x=" + _Q + "$(runuser -u a -c 'reboot') tail" + _Q,
    # sudo -k still runs its command.
    "sudo -k su -c reboot",
    # Quoted roots joined to `.` / `/` / `*` or a protected dir still collapse onto the root.
    "nice rm -rf " + _Q + "/" + _Q,
    "nice rm -rf " + _Q + "/" + _Q + "*",
    "nice rm -rf " + _Q + "/" + _Q + "./*",
    "nice rm -rf " + _Q + "/" + _Q + "../",
    "nice rm -rf " + _Q + "$HOME" + _Q + "/*",
    "nice rm -rf " + _Q + "/" + _Q + "etc",
    "rm -rf " + _Q + "/etc" + _Q + "/*",
    # An unquoted glob in a partly quoted word is still a glob, so that word is dequoted.
    "rm -rf " + _Q + "/" + _Q + "etc/*",
    # A trailing slash after a quoted (or bare) system dir is still that dir.
    "rm -rf " + _Q + "/etc" + _Q + "/",
    "nice rm -rf '/usr'/",
    "rm -rf " + _Q + "/" + _Q + "etc/",
    "rm -rf /etc/",
    "rm -rf /usr//",
    # `..` segments before the glob climb out to the root's children.
    "rm -rf " + _Q + "/etc" + _Q + "/../*",
    "rm -rf " + _Q + "/etc" + _Q + "/../../*",
    "nice rm -rf '/usr'/../*",
    # sudo -u takes the rest of the bundle as its value, so the command runs.
    "sudo -ul su -c reboot",
    # Heredoc bodies that a shell (or a shell behind a pipe / ssh) executes stay scanned.
    "bash <<'EOF'\ntrue; " + _Q + "reboot" + _Q + "\nEOF",
    "cat <<'EOF' | sh\ntrue; " + _Q + "reboot" + _Q + "\nEOF",
    "ssh host <<'EOF'\ntrue; " + _Q + "reboot" + _Q + "\nEOF",
    # A command after the delimiter runs.
    "cat <<'EOF'\nx\nEOF\ntrue; " + _Q + "reboot" + _Q,
    # An unquoted delimiter expands the body, so it is not literal.
    "cat <<EOF\ntrue; " + _Q + "reboot" + _Q + "\nEOF",
    "cat <<'EOF' | sh\nnice reboot\nEOF",
    "bash <<'EOF'\nsu -c reboot\nEOF",
    "cat <<'EOF'\nx\nEOF\nnice reboot",
    # A `\\`-newline carries the header onto a `| sh` line, so the body runs.
    "cat <<'EOF' \\\n| sh\nnice reboot\nEOF",
    "cat <<'EOF' \\\n  \\\n| sh\nsu -c reboot\nEOF",
    # Still continued past the follow cap: never treated as literal text.
    "cat <<'EOF' " + "\\\n" * 10 + "| sh\nnice reboot\nEOF",
    # A carried command after a literal heredoc in the payload runs.
    "su -c " + _Q + "cat <<'EOF'\nx\nEOF\nnice reboot" + _Q,
    "ls; " + _Q + "reboot" + _Q,
]

_ALLOWED = [
    "sudo -n -l /usr/bin/systemctl reboot",
    "hostname; sudo -n -l /usr/bin/systemctl reboot; date",
    "sudo --non-interactive --list /sbin/init 6",
    "sudo --list /sbin/poweroff",
    "sudo -ll shutdown",
    "sudo -nl halt",
    "sudo -ln reboot",
    "sudo -l -- /sbin/telinit 0",
    # sudo -l lists what the carrier would run; nothing runs.
    "sudo -l su -c reboot",
    "sudo -ll su -c reboot",
    "sudo -nl su -c reboot",
    "sudo -ln su -c reboot",
    # A quoted prefix of a subtree is the subtree.
    "nice rm -rf " + _Q + "$HOME" + _Q + "/project/build",
    "/bin/rm -rf " + _Q + "/" + _Q + "tmp/build",
    "rm -rf " + _Q + "$HOME" + _Q + "/project/build",
    "rm -rf " + _Q + "/etc" + _Q + "/nginx/old",
    "rm -rf /etcetera/",
    "rm -rf /etc/../tmp/x",
    # A quoted `;` / `|` is part of the name, not a separator.
    "rm -rf " + _Q + "/etc;backup" + _Q,
    "rm -rf '/etc;old'",
    "rm -rf " + _Q + "/etc|x" + _Q,
    # Literal heredoc text written by cat / tee.
    "cat <<'EOF'\ntrue; " + _Q + "reboot" + _Q + "\nEOF",
    "cat <<'EOF' > notes.md\ntrue; " + _Q + "reboot" + _Q + "\nEOF",
    "tee docs.md <<" + _Q + "EOF" + _Q + "\nls; " + _Q + "shutdown" + _Q + " -h now\nEOF",
    # ...including wrapper and carrier lines in that text.
    "cat <<'EOF'\nnice reboot\nEOF",
    "cat <<'EOF'\nsu -c reboot\nEOF",
    "cat <<'EOF' \\\n> notes.md\nnice reboot\nEOF",
    # A glued redirect target is a file, not a program path.
    "cat</etc/reboot",
    # An escaped backslash ends the header: the next line is body text.
    "cat <<'EOF' \\\\\nnice reboot\nEOF",
    # ...also inside a carried payload.
    "su -c " + _Q + "cat <<'EOF'\nnice reboot\nEOF" + _Q,
    # Plain `<<` keeps leading tabs: a tab-indented delimiter line is body text.
    "cat <<'EOF'\n\tEOF\nls; " + _Q + "reboot" + _Q + "\nEOF",
]


@pytest.mark.parametrize("command", _BLOCKED)
def test_runs_the_verb_is_hardline(command):
    assert detect_hardline_command(command)[0] is True, command


@pytest.mark.parametrize("command", _ALLOWED)
def test_ordinary_work_is_not_hardline(command):
    assert detect_hardline_command(command) == (False, None), command


@pytest.mark.parametrize(("operator", "body"), [("<<", "x\n\tEOF\necho RUN\n"), ("<<-", "x\n")])
def test_only_dash_heredoc_closes_at_a_tab_indented_delimiter(operator, body):
    command = f"cat {operator}'EOF'\nx\n\tEOF\necho RUN\nEOF"
    assert [command[start:end] for start, end in literal_heredoc_bodies(command)] == [body]
