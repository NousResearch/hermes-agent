"""sed's `w` script command writes a file, so it is gated like the `>` redirect to the same file (#143198)."""

import pytest

from approval.detection.patterns import _OUTPUT_OPTION_WRITE_DESCRIPTION, detect_dangerous_command
from approval.detection.shell_tokens import words_without_redirections
from approval.gate import check_all_command_guards


@pytest.mark.parametrize("command", [
    'sed -n "w $HOME/.ssh/config" payload',
    'sed -n "w $HOME/.ssh/authorized_keys" key.pub',
    'sed -n "w $HOME/.hermes/config.yaml" policy.yaml',
    'sed -n "s/x/y/w $HOME/.bashrc" input',
    'sed -n "1w $HOME/.ssh/config" input',
    'sed -n "1,2w $HOME/.ssh/config" input',
    'sed -n "$ w $HOME/.ssh/config" input',
    'sed -n "w$HOME/.ssh/authorized_keys" key.pub',
    'sed -n "s/x/y/w/etc/passwd" payload',
    'sed -n "w $HOME/.netrc" input',
    "sed -n 'w /etc/hosts' input",
    # The script holds shell separators, `s` flags, or several commands.
    "sed 's|a|b|gw /etc/hosts' input",
    "sed -n 'p;w /etc/hosts' input",
    "sed -n '/a|b/w /etc/hosts' input",
    "sed -n 'p\nw /etc/hosts\np' input",
    "sed 's/\\//x/w /etc/hosts' input",
    # Where the script comes from.
    "sed -e p -e 'w /etc/hosts' input",
    "sed -ne 'w /etc/hosts' input",
    "sed -n --expression 'w /etc/hosts' input",  # `-n` first: the `sed -i` rows already match an option with an `i`
    "sed -n --line-length 5 'w /etc/hosts' input",
    "sed -l 5 'w /etc/hosts' input",
    "sed -n -i.new 'w /etc/hosts' input",
    "gsed -n 'w /etc/hosts' input",
    "cat payload | sudo sed -n 'w /etc/hosts'",
    "(sed -n 'w /etc/hosts' input)",
    "sed -n 'W /etc/hosts' input",
    "sed 's/x/y/Mw /etc/hosts' input",
    "sed -n -- 'w /etc/hosts' input",
    "sed -l 'w /etc/hosts' input",  # BSD: no value
    # GNU's option prefixes, and every way to give `-l` its number.
    "sed -n --expr='w /etc/hosts' input",
    "sed -n --e 'w /etc/hosts' input",
    "sed -n -l +5 'w /etc/hosts' input",
    "sed -n --line-length 0x10 'w /etc/hosts' input",
    "sed -nlf 'w /etc/hosts' input",
    "sed -lf -n 'w /etc/hosts' input",
    "sed -lne 'w /etc/hosts' -e p input",  # BSD: `-l -n -e SCRIPT`
    "sed -n -li bak 'w /etc/hosts' input",
    # The shell takes a redirection out before sed sees its arguments.
    "sed -n 2>/dev/null 'w /etc/hosts' input",
    "sed -n>/dev/null 'w /etc/hosts' input",
    "sed -n < input 'w /etc/hosts'",
    "sed -n 2>&1 'w /etc/hosts' input",
    "sed -n >& log 'w /etc/hosts' input",
    "sed -n &>/dev/null 'w /etc/hosts' input",
    "sed -n -e 2>/dev/null 'w /etc/hosts' input",
    "sed -n {fd}>/dev/null 'w /etc/hosts' input",
    "sed -n {fd}>>log 'w /etc/hosts' input",
    "sed -n {fds[0]}<> log 'w /etc/hosts' input",
    "sed -n 2> >(cat) 'w /etc/hosts' input",
    "sed -n < <(echo x) 'w /etc/hosts'",
    "sed -n < <(cat <(echo ')') $(echo x)) 'w /etc/hosts'",
    "sed -n < $(echo input) 'w /etc/hosts'",
    "sed -n < `echo input` 'w /etc/hosts'",
    "sed -n <<< 'some text' 'w /etc/hosts'",
    "sed -n 2>'a log' 'w /etc/hosts' input",
    # An argument, not a redirection.
    "sed -n -f '>' -e 'w /etc/hosts' input",
    "sed -n -f \">\" -e 'w /etc/hosts' input",
    "sed -n -f <(echo p) -e 'w /etc/hosts' input",
    # `>&-` is complete without a target.
    "sed -n 2>&-'w /etc/hosts' input",
    # `&>` takes no descriptor: the number is the option's value.
    "sed -n -f 2&>log -e 'w /etc/hosts' input",
    "sed -n --line-length 5&>/dev/null 'w /etc/hosts' input",
    # Whatever stands after GNU's separate `-l` is its value.
    "sed -n -l 5x 'w /etc/hosts' input",
    "sed -n -l ' 5' 'w /etc/hosts' input",
    "sed -n --line-length 5x 'w /etc/hosts' input",
    "sed -n --l ' +5' 'w /etc/hosts' input",
    "sed -n -l $(tput cols) 'w /etc/hosts' input",
    "sed -l -e > log -e 'w /etc/hosts' input",
    # An empty argument is an argument.
    "sed -n -e '' -e 'w /etc/hosts' input",
    'sed -n -e "" -e \'w /etc/hosts\' input',
    "sed -n --expression '' -e 'w /etc/hosts' input",
    "sed -n --line-length '' 'w /etc/hosts' input",
    "sed -n -f '' -e 'w /etc/hosts' input",
    "sed -n -e $'' -e 'w /etc/hosts' input",
    "s''ed -n -e '' -e 'w /etc/hosts' input",
    r"sed -n -i '' p\;w/etc/hosts input",
    "sed -n -e ''$IFS-e 'w /etc/hosts' input",
    "sed -n -e '' -e 'a t\\\nw /etc/hosts' input",
    "sed -n -e $'\\'' -e '' -e 'a t\\\nw /etc/hosts' input",
    # An escaped character is text, not shell syntax.
    r"sed -n -e s/a/\)/ -e 'w /etc/hosts' input",
    r"sed -n -e /\)/p -e 'w /etc/hosts' input",
    r"sed -n -f \> -e 'w /etc/hosts' input",
    r"sed -n -f \< -e 'w /etc/hosts' input",
    r"sed -n -e \# -e 'w /etc/hosts' input",
    r"sed -n -e p\;w\ /etc/hosts input",
    r"sed -n -f <(echo \#) -e 'w /etc/hosts' input",
    r"sed -n < <(echo \() 'w /etc/hosts'",
    r"sed -n 2> >(echo \)) 'w /etc/hosts' input",
    "sed -n -f \\\r -e 'w /etc/hosts' input",
    # The same in a command another one carries.
    "bash -c \"sed -n -e '' -e 'w /etc/hosts' input\"",
    r"""bash -c "sed -n -e '' -e \"w \$HOME/.ssh/config\" input" """,
    r"""bash -c 'sed -n -e s/a/\)/ -e "w /etc/hosts" input'""",
    "bash \\\n  -c \"sed -n -e '' -e 'w /etc/hosts' input\"",
    "eval \"sed -n -e '' -e 'w /etc/hosts' input\"",
    "cat > log <<'EOF'\nit's\nEOF\nsed -n -e '' -e 'w /etc/hosts' input",
    "printf '\x1b]0;t'; sed -n -e '' -e 'w /etc/hosts' input; printf '\x07'",
    "eval 'cd . && \\\nsed -n -e \"\" -e \"w /etc/hosts\" input'",
    # A backslash before a newline that does not continue the line.
    "# old \\\nsed -n -e '' -e \\\n 'w /etc/hosts' input",
    "echo a\\\\\nsed -n -e '' -e 'w /etc/hosts' input",
    "sed -n \\\r\n -e '' \\\r\n -e 'w /etc/hosts' input",
    # A backslash as the delimiter of `s`.
    r"sed -n 's\x\y\w /etc/hosts' input",
    r'sed -n "p;s\\x\\y\\w /etc/hosts" input',
    "echo $(sed -n -e '' -e 'w /etc/hosts' input)",
    # A backtick body has escapes of its own.
    r"""echo "`sed -n \"w /etc/hosts\" input`" """,
    # BSD's `-i` and `-I` take the backup suffix as a word of its own.
    "sed -n -i .bak 'w /etc/hosts' input",
    "sed -n -I .bak 'w/etc/hosts' input",
    "sed -E -i .bak 'w /etc/hosts' input",
    "gsed -i .bak 'w /etc/hosts' input",
    "sed -n -i bak 'w /etc/hosts' input",
    "sed -n -i '' 'w /etc/hosts' input",
    # `s` with a delimiter that can be part of a word.
    "sed -n 's_x_y_w /etc/hosts' input",
    "sed 's-x-y-gw /etc/hosts' input",
    "sed -n 'sXxXyXw /etc/hosts' input",
    "sed 's1x1y1gw /etc/hosts' input",
    "sed 's x y gw /etc/hosts' input",
    "sed -n '/x/Is_x_y_w /etc/hosts' input",
    "sed -n 'p; s_x_y_w /etc/hosts' input",
    "sed -n 's|a|b|;s_x_y_w /etc/hosts' input",
    # Not clearly the text of one `s` command.
    "sed 's|a|b|\nw /etc/hosts' input",
    "sed 's|a|b|;w /etc/hosts' input",
    "sed -n 'p\ns_x_y_w /etc/hosts' input",
    "sed 'a t \\\\\nw /etc/hosts' input",
])
def test_sed_write_to_a_sensitive_file_is_flagged(command):
    assert detect_dangerous_command(command)[1] == _OUTPUT_OPTION_WRITE_DESCRIPTION


@pytest.mark.parametrize("command", [
    'sed -n "w /tmp/out" input',
    'sed -n "w $HOME/notes.txt" input',
    'sed -n "w$HOME/notes.txt" input',
    'sed -n "w $HOME/.sshx" input',
    'sed -n "w $HOME/.bashrc.bak" input',
    # Reading a sensitive file, or `w` as text.
    "sed -n 'w /tmp/out' ~/.bashrc",
    "sed 's/hello/world/' ~/.ssh/config",
    "sed 's/^/w /' ~/.bashrc",
    "sed p /srv/w/etc/hosts",
    "sed -e p /srv/w/etc/hosts",
    "sed -f prog.sed /srv/w/etc/hosts",
    "sed --file prog.sed /srv/w/etc/hosts",
    "sed 's|^-w /etc/passwd|passwd:|' audit.rules",
    "sed 's|docker run -w /etc/app|docker run|' README.md",
    "sed 's|tool -pw /etc/app|tool|' README.md",
    "sed 's|old|new /etc/hosts|' input",
    "sed -n '/show /p' /etc/hosts",
    "sed 's|/mnt/\\w/etc/|/etc/|g' file",
    "sed 's|/srv/w/etc/app|/srv/app|' file",
    "sed '1,5s#foo#w /etc/hosts#' input",
    "sed 's|foo|w /etc/hosts|w /tmp/out' input",
    "sed 's_docker run -w /etc/app_docker run_' README.md",
    "sed --fil=prog.sed /srv/w/etc/hosts",
    "sed -i p /srv/w/etc/hosts",
    "sed -i.bak p /srv/w/etc/hosts",
    "sed -n p < 'show w /etc/hosts'",
    "sed -n p {fd}< 'show w /etc/hosts'",
    "sed -n p < <(echo 'w /etc/hosts')",
    "sed -n p <(echo x) /srv/w/etc/hosts",
    "sed -n -l 5x p /srv/w/etc/hosts",
    "sed -n -l 5&>log p /srv/w/etc/hosts",
    "sed -n p input # 'w /etc/hosts'",
    "echo $(sed -n) 'w /etc/hosts'",
    "echo `sed -n` 'w /etc/hosts'",
    "sed -n p 2> >(cat); echo -e 'w /etc/hosts'",
    "echo \"sed -n 'w /etc/hosts' input\"",
    "sed p input | tail -f w /etc/hosts",
    "sed -n -e '' -e 'w /tmp/out' input",
    r"sed -n -e s/a/\)/ -e 'w /tmp/out' input",
    r"sed -n p input \; 'w /tmp/out'",
    r"sed 's/\w /etc hosts/' input",
    "sed -n -e '' ~/.ssh/config",
])
def test_sed_that_writes_no_sensitive_file_runs(command):
    assert detect_dangerous_command(command) == (False, None, None)


def test_words_are_read_without_a_clobbering_redirection():
    # On its own: the detector also scans a copy with `>|` spelled `>`, which hides a mistake here.
    assert words_without_redirections("sed -n 2>| log p input; next", 0) == ["sed", "-n", "p", "input"]


def test_cron_refuses_the_sed_write_like_the_redirect(monkeypatch):
    from hermes_cli import config
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("approval.context._get_cron_approval_mode", lambda: "deny")
    for command in ("cat payload > ~/.ssh/config", 'sed -n "w $HOME/.ssh/config" payload'):
        assert not check_all_command_guards(command, "local")["approved"], command
    for command in ("sed 's|/mnt/\\w/etc/|/etc/|g' file", "sed 's|foo|w /etc/hosts|' input"):
        assert check_all_command_guards(command, "local")["approved"], command
    assert check_all_command_guards('sed -n "w /tmp/out" payload', "local")["approved"]
