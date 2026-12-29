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
        # Also when the reader takes a pattern or an option value before the here-document.
        "grep PASSWORD <<EOF\nMY_DB_PASSWORD=$MY_DB_PASSWORD\nEOF",
        "grep PASSWORD<<EOF\nMY_DB_PASSWORD=$MY_DB_PASSWORD\nEOF",
        "grep PASSWORD <<-'EOF'\nMY_DB_PASSWORD=placeholder\nEOF\nsudo env",
        "head -n 5 <<EOF\nMY_DB_PASSWORD=$MY_DB_PASSWORD\nEOF",
        'grep -i password <<< "$(env)"',
        "./run.sh | rg PASSWORD",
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
        # Other everyday filters print files the same way.
        "rg AUTH_ scripts/publish.sh",
        "rg -N AUTH_",
        "egrep 'AUTH|TOKEN' scripts/publish.sh",
        "fgrep AUTH_ scripts/publish.sh",
        "mawk '/AUTH/' scripts/publish.sh",
    ],
)
def test_file_a_reader_prints_stays_readable(command):
    text = f"HOME=/root\nMY_DB_PASSWORD={FAKE}\nLANG=C"
    assert redact_terminal_output(text, command, force=True) == text


@pytest.mark.parametrize("command", ["rg PASSWORD .env", "fgrep PASSWORD ~/.bashrc", "egrep -i password .env", "mawk '/password/' .env"])
def test_added_filters_read_a_secret_file_like_grep(command):
    # A lower-case name: only the secret-file pass masks it, the whole-line pass for program output does not.
    assert FAKE not in redact_terminal_output(f"HOME=/root\napp_db_password={FAKE}\n", command, force=True)


@pytest.mark.parametrize("command", ["rg .env app.py", "egrep .bashrc app.py", "fgrep .env app.py", "mawk .env app.py"])
def test_added_filters_do_not_take_their_pattern_for_a_secret_file(command):
    text = "MAX_TOKENS = 100\nrun(APP_AUTH_MODE=password)\n"
    assert redact_terminal_output(text, command, force=True) == redact_terminal_output(text, "grep .env app.py", force=True)
    assert redact_terminal_output(text, command, force=True) != redact_terminal_output(text, "cat .env", force=True)


def test_whole_line_pass_follows_the_redaction_preference(monkeypatch):
    line = f"MY_DB_PASSWORD={FAKE}"
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    assert redact_terminal_output(line, "python3 dump_env.py") == line
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    assert FAKE not in redact_terminal_output(line, "python3 dump_env.py")
