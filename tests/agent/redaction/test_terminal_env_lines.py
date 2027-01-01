"""Whole-line secret assignments mask in terminal output. Regression for #163227."""

import pytest

from agent.redact import redact_terminal_output

FAKE = "Zq9xFAKEfakeFAKE1234abcd"


@pytest.mark.parametrize(
    "command",
    [
        "cat /proc/1234/environ",
        "tr '\\0' '\\n' < /proc/1234/environ",
        "docker inspect web",
        "systemctl show -p Environment web.service",
        "echo MY_DB_PASSWORD=" + FAKE,
    ],
)
def test_whole_line_secret_masks_for_non_env_dump_commands(command):
    red = redact_terminal_output(f"MY_DB_PASSWORD={FAKE}", command, force=True)
    assert FAKE not in red
    assert red.startswith("MY_DB_PASSWORD=")


@pytest.mark.parametrize(
    "line",
    [
        "export MY_DB_PASSWORD=" + FAKE,
        'MY_DB_PASSWORD="' + FAKE + '"',
        "MY_DB_PASSWORD='" + FAKE + "'",
        "DB_PASS=" + FAKE,
        "CLIENT_SECRET=" + FAKE,
    ],
)
def test_whole_line_secret_forms_mask(line):
    assert FAKE not in redact_terminal_output(line, "echo x", force=True)


@pytest.mark.parametrize(
    "line",
    [
        "MAX_TOKENS=100000",
        "HOME=/home/user",
        "EDITOR=vim",
        "MAX_TOKENS = 100000",
        "    MAX_TOKENS=100000",
        "    retries = 3",
    ],
)
def test_whole_line_pass_preserves_non_secret_and_code(line):
    assert redact_terminal_output(line, "python3 show_config.py", force=True) == line


@pytest.mark.parametrize(
    "command",
    [
        "sudo env",
        "sudo -u root /usr/bin/printenv",
        "bash -c env",
        "timeout 5 env",
        "ssh host printenv",
        "docker exec web env",
        "python3 dump_env.py",
        # A reader that only filters a pipe names no file.
        "python3 dump_env.py | grep -i password",
        "./run.sh | sed -n '1,5p'",
        "./run.sh | head -n 5",
        "./run.sh | grep -m 1 PASSWORD",
        "./run.sh 2>&1 | awk '{print $0}'",
        # A reader behind a wrapper is not known to print a file that may stay readable.
        "sudo cat /etc/app/.env",
        # A reader that writes a file or echoes a here-document prints no file either.
        "cat > app.py <<'EOF'\nprint(1)\nEOF\npython3 app.py",
        "cat <<EOF\nit's\nEOF\nsudo env | grep PASSWORD",
        # Also when the reader takes a pattern or an option value first, or reads a program's output.
        "grep PASSWORD <<EOF\nMY_DB_PASSWORD=$MY_DB_PASSWORD\nEOF",
        "grep PASSWORD<<EOF\nMY_DB_PASSWORD=$MY_DB_PASSWORD\nEOF",
        "grep PASSWORD <<-'EOF'\nMY_DB_PASSWORD=placeholder\nEOF\nsudo env",
        "head -n 5 <<EOF\nMY_DB_PASSWORD=$MY_DB_PASSWORD\nEOF",
        'grep -i password <<< "$(env)"',
        'rg -i password <<< "$(env)"',
        "cat < <(env)",
        "cat <(env)",
        "head -n 5 < <(env)",
        "cat notes.txt > copy.txt && sudo env",
        "cat notes.txt &>/dev/null && sudo env",
        "cat notes.txt>copy.txt && sudo env",
        "cat notes.txt >& copy.txt && sudo env",
        ">copy.txt cat notes.txt && sudo env",
        # A reader that prints nothing of the file it names: quiet, counting, listing, editing in place.
        "grep -q root /etc/passwd && sudo env",
        "grep --quiet root /etc/passwd && sudo env",
        "grep -l PASSWORD *.conf && sudo env",
        "grep -c PASSWORD app.conf && sudo env",
        "sed -i s/a/b/ app.conf && ./run.sh",
        "sed -ni.bak s/a/b/ app.conf && ./run.sh",
        "sed --in-place=.bak s/a/b/ app.conf && ./run.sh",
        "grep --cou PASSWORD app.conf && sudo env",
        "grep -L PASSWORD *.conf && sudo env",
        "rg -q PASSWORD && sudo env",
        "rg --files && sudo env",
        "rg --count-matches PASSWORD app.conf && sudo env",
        "git grep --name-only PASSWORD && sudo env",
        # A reader that names no file: its program, pattern or option value is not one.
        "awk 'BEGIN{for(k in ENVIRON) print k\"=\"ENVIRON[k]}'",
        "awk 'BEGIN{print 1}' 2> /dev/null && sudo env",
        "awk 'BEGIN{print 1}'\nsudo env",
        "awk -f dump.awk && sudo env",
        "grep -e foo && sudo env",
        "head -n 5 && sudo env",
        "head -c 5 && sudo env",
        "grep -A 3 PASSWORD && sudo env",
        "sed -l 5 p && sudo env",
        "cat notes.txt 1>copy.txt && sudo env",
        "cat notes.txt 2>&1>/dev/null && sudo env",
        # An assignment's value is no command, nor is the end of a ``$(...)`` the end of a subshell.
        "VERSION=$(sudo cat version.txt)\n./run.sh",
        'MSG="show more rows" ./run.sh',
        "head -n $(cat n.txt) && sudo env",
        "cat > notes.md <<\\EOF\nmore text here\nEOF\nsudo env",
        "cat > notes.md <<-EOF\n\tcat demo.sh\n\tEOF\nsudo env",
        "git show HEAD && sudo env",
        "./run.sh |\n  rg PASSWORD",
        "./run.sh \\\n  | rg PASSWORD",
        "./run.sh | rg PASSWORD",
        # A group's redirection, a label of ``case``, a here-document script: judged like the same command outside.
        "(cat notes.txt) > copy.txt && sudo env",
        "((cat notes.txt)) > copy.txt && sudo env",
        "case $1 in\n  cat) sudo env ;;\nesac",
        "ssh host <<'EOF'\ngrep -q root /etc/passwd\nsudo env\nEOF",
        "cat <(env) notes.txt",
        "tail -f <(env)",
        "grep -vFf <(cut -d= -f1 .env.example | sort) .env",
        # A here-document whose pipeline only names a shell is text; a reader in a script is judged like ``ssh host cat demo.sh``.
        "cat <<EOF | grep -v bash\nMY_DB_PASSWORD=$MY_DB_PASSWORD\ncat demo.sh\nEOF",
        "cat <<EOF | sudo grep -v ssh\nMY_DB_PASSWORD=$MY_DB_PASSWORD\ncat demo.sh\nEOF",
        "ssh host tee run.sh <<EOF\nMY_DB_PASSWORD=$MY_DB_PASSWORD\ncat demo.sh\nEOF",
        "bash -c 'tee run.sh' <<EOF\nMY_DB_PASSWORD=$MY_DB_PASSWORD\ncat demo.sh\nEOF",
        "ssh -o 'ProxyCommand=ssh jump nc %h %p 2>/dev/null' host tee run.sh <<'EOF'\nMY_DB_PASSWORD=$MY_DB_PASSWORD\ncat demo.sh\nEOF",
        "ssh host <<'EOF'\ncat demo.sh\nEOF",
        None,
    ],
)
def test_program_output_masks_whole_line_secret(command):
    red = redact_terminal_output(f"HOME=/root\nMY_DB_PASSWORD={FAKE}\nLANG=C", command, force=True)
    assert red == "HOME=/root\nMY_DB_PASSWORD=Zq9xFA...abcd\nLANG=C"


@pytest.mark.parametrize(
    "command",
    [
        "cat .env.example",
        "cat app.py",
        "cat < app.py",
        "head -20 settings.py | cat -n",
        "grep -n PASSWORD deploy/template.env",
        "sed -n '1,20p' template.yaml",
        "cd src && tail -5 config.py",
        "grep -ePASSWORD settings.py",
        "grep -rhn PASSWORD",
        "awk '/PASSWORD/ {print $0}' settings.py",
        "make build || cat build/settings.env",
        "cat /tmp/proc/self/environ.example",
        # A here-document on a later line belongs to another command; ``<<`` inside a quoted pattern is none.
        "cat demo.sh\npython3 - <<EOF\nprint(1)\nEOF",
        'grep -n "x << 3" bits.sh',
        "tail -c $((1<<20)) build.log",
        # Letters after an option that takes a value are that value, not ``-q`` / ``-i``.
        "grep -es/q/ app.py",
        "sed -es/i/x/ app.py",
        "grep -c PASSWORD app.conf; cat app.conf",
        # A redirected stderr, a line of its own, a continued line.
        "cat 2>/dev/null demo.sh",
        "cat 2> /dev/null demo.sh",
        "cat demo.sh 2>&1",
        "cat demo.sh>&2",
        "2>/dev/null cat demo.sh",
        "cat<demo.sh",
        "Get-Content -Path:demo.ps1",
        "cat demo.sh >&-",
        "cat -- -demo.sh",
        "wc -l <<EOF\ncat demo.sh",
        # A comment's apostrophe or an escaped quote in a pattern opens no quote that hides the reader or its file.
        "# Let's look at the script\ncat demo.sh",
        "echo a#b; cat demo.sh",
        "cd /srv/app # don't stop\ncat demo.sh",
        "sed 's/'\\''//g' demo.sh",
        'grep "AUTH_MODE=\\"" demo.sh',
        "grep --recursive -h AUTH_",
        "gawk '/AUTH/' demo.sh",
        # Behind a shell keyword, a group opener or an assignment the reader is still the command.
        "LANG=C cat demo.sh",
        "(cat demo.sh)",
        "( cat demo.sh )",
        "( LANG=C cat demo.sh )",
        "(set -e; cat demo.sh)",
        "{ cat demo.sh; }",
        "time cat demo.sh",
        "! cat demo.sh",
        "if cat demo.sh; then :; fi",
        "if [ -f demo.sh ]; then cat demo.sh; fi",
        "if false; then :; elif cat demo.sh; then :; fi",
        "if false; then :; else cat demo.sh; fi",
        "while cat demo.sh; do break; done",
        "until cat demo.sh; do :; done",
        'for f in demo.sh; do cat "$f"; done',
        "pwd\ncat demo.sh",
        "cd repo\nexport NODE_ENV=test\ncat demo.sh",
        "cat demo.sh \\\n  | head -5",
        "cat <<EOF > notes.md\nit's fine\nEOF\ncat demo.sh",
        "type C:\\app\\demo.cmd 2>nul",
        # Other everyday readers.
        "git show HEAD:scripts/publish.sh",
        "git -C repo show HEAD:scripts/publish.sh",
        "git --no-pager show v1.2:scripts/publish.sh",
        "git grep -h AUTH_",
        "rg AUTH_ scripts/publish.sh",
        "rg -N AUTH_",
        "egrep 'AUTH|TOKEN' scripts/publish.sh",
        "fgrep AUTH_ scripts/publish.sh",
        "mawk '/AUTH/' scripts/publish.sh",
        "(cat .env.example) 2>&1",
        "((cat demo.sh) 2>/dev/null) >&2",
        "case $1 in\n  show) cat demo.sh ;;\nesac",
        "bash <<'EOF'\ntrue\nEOF\ncat demo.sh",
        "grep -Ev 'fish|bash' <<'EOF'\nps eww\nEOF\ncat demo.sh",
        # An escaped quote ends no quote, unless none is left to close it (a Windows directory).
        'grep -A2 "\\"a > b\\"" demo.sh',
        'grep "a\\" | b" demo.sh',
        'grep "a\\\\\\" | b" demo.sh',
        'grep \\"version\\" demo.sh; echo "x"',
        "grep it\\'s demo.sh; echo 'x'",
        "sed s/\\)//g demo.sh",
        "grep foo\\( demo.sh; (cat demo.sh) 2>&1",
        'echo "a\\\\"; cat "demo.sh"',
        'cd "C:\\srv\\" && cat demo.sh',
        # The patterns or the program come from ``<(...)``, the text from the file.
        "grep -f <(cut -d= -f1 names) demo.sh",
        "grep --file <(cut -d= -f1 names) demo.sh",
        "awk -f <(printf '{print}') demo.sh",
    ],
)
def test_file_a_reader_prints_stays_readable(command):
    text = f"HOME=/root\nMY_DB_PASSWORD={FAKE}\nLANG=C"
    assert redact_terminal_output(text, command, force=True) == text


@pytest.mark.parametrize("command", ["rg PASSWORD .env", "fgrep PASSWORD ~/.bashrc", "egrep -i password .env", "mawk '/password/' .env"])
def test_added_filters_read_a_secret_file_like_grep(command):
    # A lower-case name: only the secret-file pass masks it, the whole-line pass for program output does not.
    assert FAKE not in redact_terminal_output(f"HOME=/root\napp_db_password={FAKE}\n", command, force=True)


@pytest.mark.parametrize("command", [
    "rg .env app.py", "egrep .bashrc app.py", "fgrep .env app.py", "mawk .env app.py",
    # Nor an option's value, nor a word of a later line.
    "rg -t py .env app.py", "rg -n TODO app.py\nls .env", "grep -n TOKEN -e:.env app.py",
    "rg -g '!node_modules' .env app.py", "rg -A 3 .env app.py", "egrep -A 3 .env app.py", "fgrep -B 2 .env app.py",
    "egrep -n TODO app.py\nls .env", "fgrep -n TODO app.py\nls .env", "mawk /TODO/ app.py\nls .env", "gawk /TODO/ app.py\nls .env",
])
def test_added_filters_do_not_take_their_pattern_for_a_secret_file(command):
    text = "MAX_TOKENS = 100\nrun(APP_AUTH_MODE=password)\n"
    assert redact_terminal_output(text, command, force=True) == redact_terminal_output(text, "grep .env app.py", force=True)
    assert redact_terminal_output(text, command, force=True) != redact_terminal_output(text, "cat .env", force=True)


def test_shell_source_a_reader_prints_is_not_rewritten():
    source = 'AUTH_ARGS=()\nAUTH_MODE="anonymous"\nAPI_KEY=your-key-here\nDB_PASSWORD=${DB_PASSWORD:-}\n'
    assert redact_terminal_output(source, "git show HEAD:scripts/publish.sh", force=True) == source
    assert redact_terminal_output(source, "rg -N 'AUTH|KEY|PASSWORD' scripts/publish.sh", force=True) == source


@pytest.mark.parametrize(
    "command",
    [
        "git show HEAD:.env",
        "git -C /srv/app show HEAD:deploy/.env",
        "git show :0:.env",
        "rg PASSWORD .env",
        "fgrep PASSWORD .env",
        "grep -ePASSWORD .env",
        "cd /srv/app\ncat .env",
        "cat 2>/dev/null .env",
        "2>/dev/null cat .env",
        "cat<.env",
        "grep --regexp=PASSWORD .env",
        "git --git-dir /srv/app/.git show HEAD:.env",
        "git --work-tree /srv/app show HEAD:.env",
        "rg -N -ePASSWORD .env",
        "LANG=C grep PASSWORD .env",
        "(cd /srv/app && cat .env)",
        'sed "s/\\"//g" .env',
        # As before the reader's arguments were parsed: named behind a wrapper on a later line, in a script fed to a shell.
        "cat README.md\nsudo cat .env",
        "/bin/cat README.md\nsudo cat .env",
        "Get-Content README.md\nsudo cat .env",
        "type README.md\npwsh -Command Get-Content -Path:.env",
        "cat README.md\n# the user's settings\ncat .env",
        "ssh host <<'EOF'\ncd /srv/app && cat .env\nEOF",
        # Redirections after a group, however nested.
        "(cat .env) 2>&1",
        "(cd /srv/app && cat .env) 2>/dev/null",
        "(cat .env) >&2",
        "((cat .env) 2>&1)",
        "((cat .env) 2>/dev/null) >&2",
        "(cat .env) <> scratch.txt",
        "(cat .env) <<< x",
        "( (cat .env) 2>&1 ) | cat -n",
        '(grep "(" .env) 2>&1',
        "(cat $(ls -d app.py) .env) 2>&1",
        "echo $(cd /srv/app; cat .env) done",
        # A script fed to a shell, by the readers the loose reading does not know.
        "ssh host <<'EOF'\nrg PASSWORD .env\nEOF",
        "bash <<EOF\ngit show HEAD:.env\nEOF",
        "rg x <(sort .env)",
        # An escaped quote or parenthesis is an ordinary character.
        'rg \\"KEY\\" .env; echo "ok"',
        'echo \\"a\\"; git show HEAD:.env; echo "ok"',
        "rg main\\) .env",
        "echo it\\'s; git show HEAD:.env; echo 'ok'",
        'rg \\" .env \\"',
    ],
)
def test_secret_file_read_by_any_reader_is_masked(command):
    red = redact_terminal_output(f"HOME=/root\nmy_db_password: {FAKE}\nMY_DB_PASSWORD={FAKE}", command, force=True)
    assert FAKE not in red


@pytest.mark.parametrize("command", ["cat /proc/$$/environ", "/usr/bin/printenv -0", "head -c 4096 /proc/$(echo $$ | head -1)/environ"])
def test_masked_value_ends_at_its_nul_record(command):
    records = f"HOME=/srv\nMY_DB_PASSWORD={FAKE}\nLANG=C\n"
    red = redact_terminal_output(records.replace("\n", "\0"), command, force=True)
    assert FAKE not in red
    assert red.replace("\0", "\n") == redact_terminal_output(records, command, force=True)
    empty = "HOME=/srv\0API_KEY=\0DB_PASSWORD=\0LANG=C\0API_KEY=\0"
    assert redact_terminal_output(empty, command, force=True) == empty


@pytest.mark.parametrize("command, before, text", [
    ("cat .env", "", f"MY_DB_PASSWORD={FAKE}\n"),
    ("cat a.env .env", "HOME=/srv\n", f"MY_DB_PASSWORD={FAKE}\n"),
    ("./run.sh", "", f"postgresql://u:{FAKE}@h/db\n"),
])
def test_utf16_output_is_not_read_as_nul_records(command, before, text):
    output = before + text.encode("utf-16-le").decode()
    assert FAKE not in redact_terminal_output(output, command, force=True).replace("\0", "")


def test_whole_line_pass_follows_the_redaction_preference(monkeypatch):
    line = f"MY_DB_PASSWORD={FAKE}"
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    assert redact_terminal_output(line, "python3 dump_env.py") == line
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    assert FAKE not in redact_terminal_output(line, "python3 dump_env.py")
