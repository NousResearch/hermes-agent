"""The hardline floor judges shell quoting on the AUTHOR's text, not on normalized text.

``_normalize_command_for_detection`` strips backslash escapes so ``r\\m`` cannot hide ``rm``. That
is right for pattern matching but wrong for quote tracking: ``\\"`` becomes ``"`` and flips quote
parity. Two consumers paid for it in opposite directions:

* false positive — a shell-valid ``grep -o "[^\\"]*" f`` lexed as unterminated and hit the
  unconditional block (118 of 125 hardline blocks in one week of real agent use, all benign greps);
* bypass — ``cat "f\\"n.txt"; rm -rf --no-preserve-root /`` put the ``; rm`` start "inside" a
  phantom quote, so no command start was marked and the floor let it through.

Direction from #85922 (@Soju06): read quote state from the raw command (only quoted newlines masked).
"""
import pytest

from approval.detection.patterns import detect_dangerous_command, detect_hardline_command


@pytest.mark.parametrize("command", [
    'grep -o "[^\\"]*" f',
    r'grep -n "^from\|^__all__\|^    \"" tools/environments/__init__.py | head -15',
    r'egrep -n "alpha\"beta|gamma" input.txt',
    r'grep -v "^./tests/\|def \|\"\"\"" x.py | grep -v "read_only=True"',
    'grep -n "; reboot" f.txt',
    'echo "value is ${HOME}/x"',
])
def test_escaped_quotes_in_a_valid_grep_pattern_are_not_malformed(command):
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command) == (False, None, None)


@pytest.mark.parametrize(("command", "description"), [
    (r'cat "f\"n.txt"; rm -rf --no-preserve-root /', "recursive delete of root filesystem"),
    (r'echo "a\"b"; reboot', "system shutdown/reboot"),
    (r'echo "a\"b" && rm -rf ~', "recursive delete of home directory"),
    (r'echo "a\"b"; rm${IFS}-rf${IFS}/', "recursive delete of root filesystem"),
    (r'grep -n "prefix \"quoted\" suffix" input.txt; reboot', "system shutdown/reboot"),
    ("printf \\\\\nreboot", "system shutdown/reboot"),
    ("grep 'unterminated", "command parser limit or malformed executable payload"),
    (r'echo "a\"b"; $(echo reboot)', "system shutdown/reboot"),
    (r'echo "a\"b"; {rm,-rf,/}', "recursive delete of root filesystem"),
    (r"""echo 'don'\''t'; $(echo reboot)""", "system shutdown/reboot"),
    (r'echo "a\\"; (reboot)', "system shutdown/reboot"),
    (r'echo "a\"b";${IFS}bash${IFS}-c${IFS}"reboot"', "system shutdown/reboot"),
    (r"'a\'; $(echo reboot)", "system shutdown/reboot"),
    (r'"a\\\""; $(echo reboot)', "system shutdown/reboot"),
])
def test_escaped_quote_before_a_hardline_command_does_not_hide_it(command, description):
    assert detect_hardline_command(command) == (True, description)


# cmd and PowerShell read `\` literally (ssh may hand the text to either), so `"logs\"` is closed
# there and the `&` / `;` after it starts a real command.
@pytest.mark.parametrize(("command", "description"), [
    (r'cmd /c "dir \"logs\\\" & shutdown /s /t 0"', "system shutdown/reboot"),
    (r'cmd.exe /c "dir \"logs\\\" & shutdown /s /t 0"', "system shutdown/reboot"),
    (r'$COMSPEC /c "dir \"logs\\\" & shutdown /s /t 0"', "system shutdown/reboot"),
    (r'"C:\Windows\System32\cmd.exe" /c "dir \"logs\\\" & shutdown /s /t 0"', "system shutdown/reboot"),
    (r'c\md /c "dir \"logs\\\" & shutdown /s /t 0"', "system shutdown/reboot"),
    (r'C=c; ${C}md /c "dir \"logs\\\" & shutdown /s /t 0"', "system shutdown/reboot"),
    (r'$SHELL_BIN win "dir \"logs\\\" & shutdown /s /t 0"', "system shutdown/reboot"),
    (r'c{m..m}d /c "dir \"logs\\\" & shutdown /s /t 0"', "system shutdown/reboot"),
    ('c\\\nmd /c "dir \\"logs\\\\\\" & shutdown /s /t 0"', "system shutdown/reboot"),
    (r'ssh win "dir \"logs\\\" & shutdown /s /t 0"', "system shutdown/reboot"),
    (r'"C:\Windows\System32\OpenSSH\ssh.exe" win "dir \"logs\\\" & shutdown /s /t 0"',
     "system shutdown/reboot"),
    (r'''pwsh -c "Write-Host \"it's\"; copy a.txt \"logs\\\"; Stop-Computer; dir \"x\\\""''',
     "system shutdown/reboot (PowerShell)"),
])
def test_backslash_quote_closes_the_string_for_cmd_powershell_and_ssh(command, description):
    assert detect_hardline_command(command) == (True, description)


@pytest.mark.parametrize("command", [
    r'sg dialout -c "grep -aE \"STARTED|SHUTDOWN|COMMAND|AUTH\" /var/log/kea-guard.log"',
    r'bash -c "echo \"a|shutdown|b\""',
    r"""sh -c 'echo "foo \"a|shutdown|b\" bar"'""",
    r"""eval 'echo "foo \"a|shutdown|b\" bar"'""",
    r'echo "foo \"a|shutdown|b\" bar"',
    r'echo "a\"b" "x; reboot"',
    r'echo "a\\" "x; reboot"',
    r'"a\\\"" "x; reboot"',
    r"""echo 'don'\''t; reboot'""",
    r'grep -P "(?:safe|\"|reboot)" audit.log',
])
def test_escaped_quotes_do_not_promote_quoted_data_to_command_position(command):
    assert detect_hardline_command(command) == (False, None)


@pytest.mark.parametrize(("command", "description"), [
    (r'{r\m,-rf,/}', "recursive delete of root filesystem"),
    ('$(echo${IFS}reboot)', "system shutdown/reboot"),
    ('"r\\\nm" -rf /', "recursive delete of root filesystem"),
    ('if true; th\\\nen reboot; fi', "system shutdown/reboot"),
])
def test_obfuscated_hardline_commands_still_block(command, description):
    assert detect_hardline_command(command) == (True, description)


@pytest.mark.parametrize("command", [
    'echo "foo \uff02a|shutdown|b\uff02"',
    'echo "foo \uff40a|shutdown|b\uff40"',
])
def test_fullwidth_quotes_do_not_split_quoted_strings(command):
    assert detect_hardline_command(command) == (False, None)


# cmd and ssh text keeps every pass over the escape-stripped reading, not only its command starts.
@pytest.mark.parametrize(("command", "description"), [
    (r"""cmd /c "echo \"x\\\" & bash -c 'rm -rf /' & echo \"y\\\"" """, "recursive delete of root filesystem"),
    (r"""ssh win "echo \"x\\\" & eval 'reboot' & echo \"y\\\"" """, "system shutdown/reboot"),
    (r"""${C}md /c "echo \"x\\\" & bash -c 'rm -rf /' & echo \"y\\\"" """, "recursive delete of root filesystem"),
    (r'cmd /c "dir \"x; y\" | shutdown -h now"', "system shutdown/reboot"),
])
def test_cmd_and_ssh_text_is_read_for_payloads_and_command_words_too(command, description):
    assert detect_hardline_command(command) == (True, description)


# Inside double quotes the shell drops the backslash of `\$` and `` \` ``, so the inner shell runs the substitution.
@pytest.mark.parametrize("command", [
    r'bash -c "\$(echo reboot)"',
    r'sudo bash -c "\`echo reboot\`"',
    r'eval "\$(echo reboot)"',
    r'su -c "\$(echo reboot)"',
    r'sh -c "bash\${IFS}-c\${IFS}reboot"',
])
def test_an_escaped_substitution_in_a_script_argument_is_code(command):
    assert detect_hardline_command(command) == (True, "system shutdown/reboot")


def test_env_split_string_with_an_escaped_expansion_still_blocks():
    assert detect_hardline_command(r'env -S "nice reboot || echo \"\${X}\""') == (True, "system shutdown/reboot")


@pytest.mark.parametrize("command", [
    'echo "$(bash -c "reboot")"',
    r'echo "$(bash -c "echo \"a ; b\"; reboot")"',
    r'sg dialout -c "grep -E \"a|b\" f; rm -rf --no-preserve-root /"',
    "sg dialout -c 'reboot'",
    r'watch "echo \"a ; b\"; reboot"',
    "watch -n 5 reboot",
])
def test_a_carried_script_is_read_to_its_own_end(command):
    assert detect_hardline_command(command)[0] is True


@pytest.mark.parametrize("command", [
    'watch -n 5 "ls /var/log | grep reboot"',
    r'watch "journalctl | grep -E \"halt|reboot\""',
    "watch -n reboot ls",
    r'sg adm -c "journalctl | grep -E \"halt|reboot\""',
])
def test_a_carried_harmless_script_is_not_flagged(command):
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command) == (False, None, None)


@pytest.mark.parametrize("command", [
    "flock /tmp/l -c 'sync; reboot'",
    'sudo flock -n /tmp/l --command "cd /srv && reboot"',
    'systemd-run bash -c "sync; reboot"',
    r'runuser -u bob -- sh -c "grep -E \"a|b\" f; reboot"',
    r'find . -name x -exec sh -c "sync; reboot" \;',
    'ash -c "sync; reboot"',
    "script -q -c 'sync; reboot' /dev/null",
    r'sg dialout "grep -E \"a|b\" f; reboot"',
    "trap -- 'sync; reboot' EXIT",
    "watch -dn 5 reboot",
    'systemd-run --setenv=SHELL=/bin/bash bash -c "sync; reboot"',
    r'find . -exec sh -c "ls" \; -exec sh -c "sync; reboot" \;',
    "fish --command 'sync; reboot'",
    'fish --login --command="sync; reboot"',
    'rbash -c "sync; reboot"',
    'fd x -x sh -c "sync; reboot"',
])
def test_the_script_a_launcher_hands_to_a_shell_is_read(command):
    assert detect_hardline_command(command) == (True, "system shutdown/reboot")


@pytest.mark.parametrize("command", [
    r'flock -w 5 /tmp/l -c "ls | grep -E \"halt|reboot\""',
    "flock /tmp/l grep -c reboot f",
    r'systemd-run bash -c "ls | grep -E \"halt|reboot\""',
    r"""find . -exec sh -c 'grep -c reboot "$1"' _ {} \;""",
    "trap - EXIT",
    "find . -name sh",
    "find /bin /sbin -name bash -ctime -7 -o -name reboot -ctime -7",
    "find / -name sh -executable -o -name shutdown -executable",
])
def test_a_launcher_with_a_harmless_script_is_not_refused(command):
    assert detect_hardline_command(command) == (False, None)
