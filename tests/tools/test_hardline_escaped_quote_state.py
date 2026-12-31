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
    'systemd-run /usr/bin/fish --command="sync; reboot"',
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
    "strace echo bash --command=reboot",  # --command is fish's option, and no fish is started here
    r"find . -exec echo bash --command=reboot {} \;",
    "systemd-run mytool --shell bash --command=reboot",
])
def test_a_launcher_with_a_harmless_script_is_not_refused(command):
    assert detect_hardline_command(command) == (False, None)


# `!cmd` text runs in the host's own shell: on Windows that is cmd, and nothing in the text names it.
@pytest.mark.platforms("windows")
@pytest.mark.parametrize("command", [
    r'cd "C:\build\" & shutdown /s /t 0',
    r'cd "logs\" & shutdown /s /t 0 & dir "x\"',
    r'cd "%ProgramFiles(x86)%\App\" & shutdown /s /t 0 & dir "%ProgramFiles(x86)%\App\"',
    r'cd "C:\x\"; Restart-Computer -Force',
])
def test_a_quoted_directory_does_not_hide_the_next_command_on_windows(command):
    assert detect_hardline_command(command)[0] is True


@pytest.mark.platforms("windows")
def test_an_inline_script_after_a_quoted_directory_prompts_on_windows():
    assert detect_dangerous_command(r'cd "logs\" & python -c "import os" & cd "x\"')[0] is True


@pytest.mark.parametrize("command", [
    r'plink win "dir \"logs\\\" & shutdown /s /t 0"',
    r'pwsh-preview -c "dir \"logs\\\"; Stop-Computer"',
])
def test_other_programs_that_take_a_backslash_literally_are_known(command):
    assert detect_hardline_command(command)[0] is True


@pytest.mark.parametrize("command", [
    r'su -c "grep -E \"\\\"STARTED|SHUTDOWN\\\"\" log"',
    r'curl -d "{\"q\": \"\\\"a; reboot\\\"\"}" http://h',
    r"""x="$(echo "it's")"; grep -E "\"STARTED|SHUTDOWN\"" log""",
    "git commit -F - <<'EOF'\ndon't\nEOF\ngrep -E \"\\\"a|reboot\\\"\" log",
])
@pytest.mark.platforms("posix")
def test_nested_escaped_quotes_are_data_beside_an_odd_apostrophe(command):
    assert detect_hardline_command(command) == (False, None)


def test_a_backslash_before_crlf_does_not_join_the_next_line():
    # The backslash escapes the CR; the LF still ends the command.
    assert detect_hardline_command("cd /srv \\\r\nreboot") == (True, "system shutdown/reboot")


@pytest.mark.parametrize(("command", "description"), [
    (r'echo "a\"b"; python3 -c "import os"', "script execution via -e/-c flag"),
    (r"""echo 'don'\''t'; bash -c "ls" """, "shell command via -c/-lc flag"),
    (r"""x="$(python3 -c 'print(1)')" """, "script execution via -e/-c flag"),
    (r'cmd /c "dir \"logs\\\" & python -c x"', "command parser limit or malformed executable payload"),
])
def test_an_inline_script_after_an_escaped_quote_prompts(command, description):
    assert detect_dangerous_command(command)[2] == description


def test_an_inline_script_named_in_escaped_quotes_is_data():
    assert detect_dangerous_command(r'git commit -m "doc: \"a; python3 -c x\""') == (False, None, None)


# Only the program a launcher starts can take a script; `watch -x` starts it without a shell.
@pytest.mark.parametrize("command", [
    "watch -x grep -E 'halt|reboot' log",
    "watch -n 5 --exec grep -E 'error|reboot' /var/log/syslog",
    "watch -txn 5 grep -E 'halt|reboot' log",
    "find . -type f -exec grep -l sh -c reboot {} +",
    "strace rg -t sh -c reboot",
    "strace -o trace grep sh -c reboot",
    "dbus-run-session -- grep sh -c reboot",
    "strace echo fish --command=reboot",
    "strace echo bash -c reboot",
    """rbash -c 'printf "%s\\n" "$@"' arg0 sh -c reboot""",
    """busybox ash -c 'printf "%s\\n" "$@"' arg0 sh -c reboot""",
    "script -q -O -creboot -c true",
    "script --log-timing -creboot -c true",
])
def test_words_a_launcher_passes_on_as_data_are_not_a_script(command):
    assert detect_hardline_command(command) == (False, None)


@pytest.mark.parametrize("command", [
    "watch -x sh -c reboot",
    "watch -x reboot",
    "watch -dx 'ls; reboot'",  # -d takes the x as its value: still a shell command
    r"find . -exec grep x {} \; -exec sh -c 'reboot' \;",
    r"find . -exec sudo sh -c 'reboot' \;",
    "strace -f sh -c reboot",
    "strace -f -o trace -- sh -c reboot",
    "systemd-run -p A=b --slice foo timeout 5 bash -c reboot",
    "bwrap --ro-bind / / --setenv A b sh -c reboot",
    "setarch x86_64 sh -c reboot",
    "systemd-run strace su -c reboot",
    "nsenter -t $(pidof web) -n sh -c reboot",
    "strace -f 2>log bash -c reboot",
    "fd -Hx sh -c reboot",
    "nsenter -t 1 -m chroot /host sh -c reboot",
    "nsenter -t 1 -m -- chroot /host sh -c reboot",
    r"find . -exec chroot /host sh -c reboot \;",
    "watch -sx 'ls; reboot'",
    "script -O log -c reboot",
    "script --log-out log --command reboot",
])
def test_the_program_a_launcher_starts_is_found(command):
    assert detect_hardline_command(command) == (True, "system shutdown/reboot")


# A directory, a URL scheme or a file extension called ssh or cmd starts neither.
@pytest.mark.parametrize("command", [
    r'grep -E "\"a|reboot\"" ~/.ssh/config',
    r'grep -E "\"a|reboot\"" /etc/ssh/sshd_config',
    r'grep -E "\"a|reboot\"" build.cmd',
    r'echo ssh://git@host/x; grep -E "\"a|reboot\"" log',
    r'git commit -m "see ./cmd/x: \"a; python3 -c x\""',
])
@pytest.mark.platforms("posix")
def test_a_path_named_like_ssh_or_cmd_does_not_change_the_reading(command):
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command) == (False, None, None)


@pytest.mark.parametrize("command", [
    r'/usr/bin/ssh win "dir \"logs\\\" & shutdown /s /t 0"',
    r'true;ssh win "dir \"logs\\\" & shutdown /s /t 0"',
    r'/mnt/c/Windows/System32/cmd.exe /c "dir \"logs\\\" & shutdown /s /t 0"',
    r'"C:\Windows\System32\cmd" /c "dir \"logs\\\" & shutdown /s /t 0"',
    r'%COMSPEC% /c "dir \"logs\\\" & shutdown /s /t 0"',
])
def test_a_path_to_ssh_or_cmd_itself_still_does(command):
    assert detect_hardline_command(command) == (True, "system shutdown/reboot")


# An apostrophe in a comment, a heredoc body or a nested double-quoted substitution opens no quote of the text
# around it, so what follows the substitution is a command.
@pytest.mark.parametrize("before", [
    "x=\"$(cat <<EOF\nit's\nEOF\n)\"; ",
    "x=\"$(cat <<-'EOF' | wc -l\n\tit's\n\tEOF\n)\"; ",
    "x=\"$(cat <<A <<'B'\none\nA\nit's )\nB\n)\"; ",
    "x=\"$(cat <<EOF\nit's\nEOF)\"; ",  # bash ends the body here too, with a warning
    "x=\"$(ls # it's\n)\"; ",
    "x=\"`cat <<EOF\nit's\nEOF\n`\"; ",
    "x=\"$(cat <<INFO\nI can't INFO\nINFO\n)\"; ",
])
@pytest.mark.parametrize(("command", "description"), [
    ('bash -c "reboot"', "system shutdown/reboot"),
    ("su -c 'reboot'", "system shutdown/reboot"),
    ("eval reboot", "system shutdown/reboot"),
    ("(reboot)", "system shutdown/reboot"),
    ("watch reboot", "system shutdown/reboot"),
    (r"find . -exec sh -c 'reboot' \;", "system shutdown/reboot"),
    ("rm$IFS-rf$IFS/", "recursive delete of root filesystem"),
])
def test_an_apostrophe_inside_a_substitution_does_not_hide_the_next_command(before, command, description):
    assert detect_hardline_command(before + command + "; echo ')'") == (True, description)


@pytest.mark.parametrize("command", ['bash -c "reboot"', "su -c 'reboot'", "eval reboot"])
@pytest.mark.parametrize("words", ["", '"a" ', "$(date) ", '"$((1+2))" ', '"%s (%s)" '])
def test_an_apostrophe_in_a_nested_substitution_does_not_hide_the_next_command(words, command):
    before = f"x=\"$(echo {words}\"$(echo \"it's\")\")\"; "
    assert detect_hardline_command(before + command + "; echo ')'") == (True, "system shutdown/reboot")


def test_a_program_name_built_at_run_time_is_still_read_beside_such_a_substitution():
    before = "x=\"$(cat <<<\"it's\"; echo \"$(echo \\'; cat <<\"EOF\"\n\nEOF)\")\" && "
    assert detect_hardline_command(before + "$(echo reboot); echo \"$(echo ')')\"") == (True, "system shutdown/reboot")


@pytest.mark.parametrize("command", ["python3 -c 'import os'", "bash -c 'eval \"ls\"'"])
@pytest.mark.parametrize("inner", ["cat <<EOF\nit's\nEOF", "ls # it's", 'echo "$(echo "it\'s")"'])
def test_an_apostrophe_inside_a_substitution_does_not_hide_an_inline_script(inner, command):
    assert detect_dangerous_command(f"x=\"$({inner}\n)\"; {command}; echo ')'")[0] is True


def test_an_odd_double_quote_in_a_comment_does_not_hide_an_inline_script():
    command = "echo \"$(ls # \"$(echo \"it's\")\" one \" two\necho \"a\\\"b\")\" # it's\nbash -c 'eval \"ls\"'"
    assert detect_dangerous_command(command)[0] is True


def test_a_commit_message_from_a_heredoc_keeps_its_text_as_data():
    command = "git commit -m \"$(cat <<'EOF'\nfix: don't reboot; \"x; reboot\"\n\nreboot isn't (needed)\nEOF\n)\""
    assert detect_hardline_command(command) == (False, None)


@pytest.mark.parametrize("opener", ["cat > n.txt <<EOF", "mysql db <<'EOF'", "x=\"$(cat <<EOF"])
def test_an_apostrophe_in_any_heredoc_body_hides_nothing_after_it(opener):
    before = f"{opener}\nit's\nEOF\n" + (')"; ' if opener.startswith("x=") else "")
    assert detect_hardline_command(before + "make && sudo reboot") == (True, "system shutdown/reboot")
    assert detect_hardline_command(before + r'''grep -E "\"a|reboot\"" log''') == (False, None)


# `<<WORD` in quotes or a comment, escaped, or as a shift opens no heredoc, also when a later line is that word.
@pytest.mark.parametrize("command", [
    "echo '<<EOF'\nprintf 'example\nEOF\nreboot'",
    'echo "<<EOF"\nprintf \'example\nEOF\nreboot\'',
    "# write it with cat <<EOF\nprintf 'example\nEOF\nreboot'",
    "echo \\<<EOF\nprintf 'example\nEOF\nreboot'",
    "echo $((1<<3))\ngit commit -m 'v\n3\nreboot'",
    "echo \"$(( (1 << bits) - 1 ))\"\ngit commit -m 'v\nbits\nreboot'",
    "(( x = 1 << bits ))\ngit commit -m 'v\nbits\nreboot'",
    "a[1<<3]=1\ngit commit -m 'v\n3\nreboot'",
    "a[ 1 << 3 ]=1\ngit commit -m 'v\n3\nreboot'",
    "a[1<<n+1]+=1\ngit commit -m 'v\nn\nreboot'",
    "echo $[ 1<<3 ]\ngit commit -m 'v\n3\nreboot'",
    "echo $[a[0]+1<<n ]\ngit commit -m 'v\nn\nreboot'",
    # a command also starts after a keyword, a separator and a parenthesis
    "if true; then a[1<<n+1]=1; fi\ngit commit -m 'v\nn\nreboot'",
    "true && a[1<<n+1]=1\ngit commit -m 'v\nn\nreboot'",
    "(a[1<<n+1]=1)\ngit commit -m 'v\nn\nreboot'",
    "echo file[ # ]=x <<EOF\nprintf 'example\nEOF\nreboot'",
    "echo ${s:1<<2:1}\ngit commit -m 'v\n2\nreboot'",
    'echo "${s:1<<2:1}"\ngit commit -m \'v\n2\nreboot\'',
])
def test_text_that_looks_like_a_heredoc_opener_is_not_one(command):
    assert detect_hardline_command(command) == (False, None)


@pytest.mark.parametrize("before", [
    "echo '<<B'; ",
    "# don't <<B\n",
    'x="$(ls # it\'s\n)"; ',
    "echo `ls # <<B`; ",
    "echo $((1<<B)) $(( (1) )); ",
    "(cd a); ((i++)); ",
    "mysql a <<A\nit's <<B\nA\n",
    """echo "costs 5$'"; """,
    "echo ${v/ #/x}; ",
    "echo ${v:- #}; ",
    "x=\"$(echo ${v%(} a)\"; ",
    'echo "${v:-" # "}"; ',
    'echo "${v:-"a #"}"; ',
    'echo "${v/x/" #"}"; ',
    'echo "${a:-${b:-" #"}}"; ',
    """echo "${v:-it's}"; """,  # sh and zsh run this; bash reads the apostrophe as a quote and finds no end
    """echo "${v:-it's}"; echo 'ok'; """,
    """echo "${v:-it's\na}"; echo 'ok'; """,
    """echo "${v:-it's} a" 'ok'; """,
    """x="${1:-'a\nb'}"; echo 'x'; """,
    """x="${1:-'{"a": {}, "b": "Fix #1"}'}"; """,
    """echo "('${v:-don't}')"; """,
    """echo "${v:-'tis}"; echo 'ok'; """,
    """x="${1:-'{"user": "'$USER'"}'}"; """,
    """echo "${v//\\'/'\\''}"; """,
    """echo ${v:-'}'" #"}; """,
    "x=${v:-$(cat <<A\nit's }\nA\n)}; ",
    "echo $[ $(cat <<A\n1 ]\nA\n) ]; ",
    """echo "${v#'"'}${w#'"'}" ${v/ #/x}; """,
    """echo "${v#a'"'}${w#a'"'}" ${v/ #/x}; """,
    """echo "${a:-${b:-it's}}" ${v/ #/x}; """,
    "echo $${a ${v/ #/x}; ",
    "echo a[ ${v/ #/x}; ",
    "echo a[; b[1]=2; echo ${v/ #/x}; ",
    "n=${s#item[} a[1]=2; ",
    'echo "a[" b]= ${v/ #/x}; ',
    'echo data["key]=value"; ',
    'echo \\\n  data["key]=value"; ',
    'echo \\; data["key]=value"; ',
    'x=(data["key]=value"); ',
    'echo undo data["key]=value"; ',
    "a[ # ]; ",
    "case $x in\n  item[*) echo a ;;\nesac\n",
    "x=${ cat <<A\nsay \"\nA\n}; ",
])
@pytest.mark.parametrize("delimiter", ["B", "42", "!"])
def test_a_heredoc_after_such_text_is_still_found(before, delimiter):
    command = f"{before}mysql b <<{delimiter}\nit's\n{delimiter}\nmake && sudo reboot"
    assert detect_hardline_command(command) == (True, "system shutdown/reboot")


@pytest.mark.parametrize("before", [
    "mysql a <<A\nit's\nA\n",
    "echo `ls # it's`; ",
    r"echo $'it\'s'; ",
])
def test_a_quote_in_an_earlier_body_or_comment_does_not_hide_a_heredoc(before):
    command = before + "mysql b <<B\nsay \"\nB\nmake && sudo reboot"
    assert detect_hardline_command(command) == (True, "system shutdown/reboot")


@pytest.mark.parametrize("command", [
    r'S=ss; ${S}h win "dir \"logs\\\" & python -c pass"',
    r'"$HOME/bin/${S}h" win "dir \"logs\\\" & python -c pass"',
])
def test_an_inline_script_behind_a_program_name_built_at_run_time_prompts(command):
    assert detect_dangerous_command(command)[2] == "command parser limit or malformed executable payload"


@pytest.mark.parametrize("program", ['"$HOME/bin/grep"', "${HOME}/bin/grep", '"$HOME"/bin/grep'])
@pytest.mark.platforms("posix")
def test_a_program_in_a_directory_built_at_run_time_has_a_known_name(program):
    assert detect_hardline_command(program + r''' -E "\"a|reboot\"" log''') == (False, None)
