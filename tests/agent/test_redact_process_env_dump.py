"""A running process's environment printed by ``ps e`` / ``ps -E`` / ``/proc/<pid>/environ``.

Field shape: an agent inspecting a launchd/systemd service runs
``ps eww -o command= -p <pid> | tr ' ' '\\n' | grep -E '^APP_'`` to check which variables the
service got. The output is ``NAME=value`` lines, exactly what ``env`` prints, but the command is
not an env dump to ``is_env_dump_command``, so a prefix-less secret under a secret-named
variable reached the tool result and the session store verbatim.
"""

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output

# Same shapes as the leaked values: a generated basic-auth password (24 mixed-case alphanumerics)
# and a session secret (44-char standard base64 of 32 bytes). Made up.
PASSWORD = "Tq4mZ8vKr2Lx9WbN3cHs7YpD"
SECRET = "h3N+qV8x/LmZ2rT9kWb4YcJ6sPdA1fGe7uQoXiRnE0M="
OTHER = "XPC_SERVICE_NAME=0\nHOME=/srv/app\nAPP_OIDC_ISSUER=https://accounts.example.com\n"
ENV_LINES = f"{OTHER}APP_BASIC_AUTH_PASSWORD={PASSWORD}\nAPP_BASIC_AUTH_SECRET={SECRET}\n"


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("command", [
    "ps eww -o command= -p 34048 | tr ' ' '\\n' | grep -E '^APP_|^HOME='",
    "ps -E -ww -o command= -p 62807 | tr ' ' '\\n' | grep -E '^(APP_|XPC_SERVICE)'",
    "cat /proc/1234/environ | tr '\\0' '\\n'",
    "tr '\\0' '\\n' < /proc/1234/environ",
    # The process id looked up inline; a reader other than cat.
    "cat /proc/$(pgrep app)/environ | tr '\\0' '\\n'",
    "strings /proc/$(pgrep -f 'app serve')/environ",
    "xargs -0 -n1 < /proc/$(pgrep app)/environ",
])
def test_process_env_lines_mask_secret_named_values(command):
    out = redact_terminal_output(ENV_LINES, command)
    assert PASSWORD not in out
    assert SECRET not in out
    assert "APP_BASIC_AUTH_PASSWORD=" in out and "XPC_SERVICE_NAME=0" in out  # names stay readable


@pytest.mark.parametrize("command", [
    "ps eww -o command= -p 34048",
    # Another user's service is read through sudo or doas, with or without their own options.
    "sudo ps eww -o command= -p 34048",
    "sudo -u root ps eww -o command= -p 34048",
    "sudo -uroot ps eww -o command= -p 34048",
    "doas -u app /bin/ps eww -p 34048",
    # An option's value written onto the option leaves the next word a flag.
    "ps -ocommand= eww -p 34048",
    "ps -uapp eww",
    "cd /srv/app\nsudo ps eww -o command= -p 34048",
    "PID=$(pgrep app)\nsudo ps eww -p $PID",
    # Behind a shell keyword, a group opener or an assignment.
    "if true; then ps eww -p 34048; fi",
    "(ps eww -p 34048)",
    "LANG=C ps eww -p 34048",
    "for p in 34048; do ps eww -p $p; done",
    "{ ps eww -p 34048; }",
    "if ! ps eww -p 34048; then ls; fi",
    "X='a b' ps eww -p 34048",
    "X=$(pgrep app) ps eww -p 34048",
    # Redirections after a group, a label of ``case``.
    "(ps eww) 2>&1",
    "(sudo ps eww) 2>&1",
    "((ps eww) 2>/dev/null) >&2",
    "case $1 in\n  env) ps eww -p 34048 ;;\nesac",
    # A here-document that feeds a shell is a script, also through a pipe, behind sudo or in another script.
    "ssh host <<'EOF'\nps eww -p 1\nEOF",
    "bash <<EOF\nsudo ps eww -p 1\nEOF",
    "sudo /bin/sh -s 2>&1 <<EOF\nps eww -p 1\nEOF",
    "sudo -i <<EOF\nps eww -p 1\nEOF",
    "sudo -u app -s <<EOF\nps eww -p 1\nEOF",
    'echo \\"start\\"; ps eww -p 1; echo "done"',
    "cat <<EOF | ssh host bash\nps eww -p 1\nEOF",
    "ssh host <<'EOF'\nsudo bash <<'IN'\nps eww -p 1\nIN\nEOF",
    "bash <<A\nbash <<B\nbash <<C\nbash <<D\nbash <<E\nps eww\nE\nD\nC\nB\nA",
    "bash <<EOF\necho it's\nEOF\nps eww -p 1",
    "cat <<A > a.txt; bash <<B\nit's\nA\nps eww -p 1\nB",
    # ``<<word`` in a comment, in arithmetic or in quotes opens no here-document.
    "ls # feeds it via <<EOF\nps eww -p 1\nEOF",
    "echo $((1<<n))\nps eww -p 1\nn",
    "let x=1<<n\nps eww -p 1\nn",
    "echo '<<EOF'\nps eww -p 1\nEOF",
    "cat <<EOF > a.txt\nx\nEOF\nls\nps eww -p 1\nEOF",
])
def test_one_line_ps_environment_masks_secret_named_values(command):
    line = f"/usr/bin/python3 -m app serve HOME=/srv/app APP_BASIC_AUTH_PASSWORD={PASSWORD} APP_BASIC_AUTH_SECRET={SECRET} XPC_SERVICE_NAME=0\n"
    out = redact_terminal_output(line, command)
    assert PASSWORD not in out
    assert SECRET not in out


def test_deeply_nested_shell_scripts_are_still_read():
    depth = range(1500)
    command = "\n".join([*(f"bash <<E{n}" for n in depth), "ps eww -p 1", *(f"E{n}" for n in reversed(depth))])
    assert PASSWORD not in redact_terminal_output(f"app serve APP_BASIC_AUTH_PASSWORD={PASSWORD} XPC_SERVICE_NAME=0\n", command)


def test_combined_macos_flags_print_the_environment():
    line = f"/usr/bin/python3 -m app serve HOME=/srv/app APP_BASIC_AUTH_PASSWORD={PASSWORD} XPC_SERVICE_NAME=0\n"
    assert PASSWORD not in redact_terminal_output(line, "ps -Eww -o command= -p 34048")


@pytest.mark.parametrize("command", [
    "ps eww -o command= -p 1 | tr ' ' '\\n'",
    "cat /proc/1/environ | tr '\\0' '\\n'",
    # The process id looked up inline or quoted; readers other than cat; the pattern given by an option.
    "cat /proc/$(pgrep app)/environ | tr '\\0' '\\n'",
    "cat /proc/$(pgrep -f app | head -1)/environ | tr '\\0' '\\n'",
    "strings /proc/$(pgrep -f 'app serve')/environ",
    "xargs -0 -n1 < /proc/$(pgrep app)/environ",
    'cat /proc/"$PID"/environ | tr "\\0" "\\n"',
    "grep -az -ePASSWORD /proc/1234/environ /dev/null",
    "grep -a --regexp=PASSWORD /proc/1234/environ /dev/null",
    "grep -a --regex=PASSWORD /proc/1234/environ /dev/null",
    "grep -a PASSWORD < /proc/1234/environ",
    "gawk -e1 /proc/self/environ",
    # A here-string opens no here-document: the next line is a command.
    "wc -c <<< x\ncat /proc/1/environ | tr '\\0' '\\n'\nx",
    "# what's running\ncat /proc/1/environ | tr '\\0' '\\n'",
    "echo done # note; env",
    "env&>snapshot.txt; cat snapshot.txt",
    "sudo grep -a PASSWORD /proc/1234/environ",
    "sudo sh <<EOF\ncat /proc/1/environ | tr '\\0' '\\n'\nEOF",
    "cat <(cat /proc/self/environ)",
    # The shell's own process, its last background job, every process, a thread, other lookups of the id.
    "cat /proc/$$/environ | tr '\\0' '\\n'",
    "cat /proc/$!/environ",
    "cat /proc/*/environ | tr '\\0' '\\n'",
    "cat /proc/thread-self/environ",
    "cat /proc/${PIDS[0]}/environ",
    "cat /proc/`pgrep app`/environ",
    "cat /proc/`pgrep -f app | head -1`/environ | tr '\\0' '\\n'",
])
def test_process_environment_is_redacted_exactly_like_env(command):
    # The lower-case name tells the env-dump pass from the whole-line pass every program's output gets.
    mixed = f"HOME=/srv/app\nAPP_BASIC_AUTH_SECRET={SECRET}\nMAX_TOKENS=100\nAPP_AUTH_MODE=password\napp_db_password={PASSWORD}\n"
    expected = redact_terminal_output(mixed, "env")
    assert "MAX_TOKENS=100" in expected and PASSWORD not in expected
    assert redact_terminal_output(mixed, "python3 show_env.py") != expected
    assert redact_terminal_output(mixed, command) == expected


@pytest.mark.parametrize("command", [
    "ps -ef | grep app", "ps aux", "ps -o command= -p 1", "cat /proc/1/status", "sudo ps -ef",
    # The value of a ps option is no flag letter, whatever letters it holds.
    "ps -o user -p $$ && cat app.py", "ps -o etime= -p 1", "ps -fu postgres",
    # A filter's pattern is not the file it reads.
    "grep /proc/self/environ notes.md", "grep 'cat /proc/self/environ' notes.md",
    # Only the file itself, under /proc.
    "cat /srv/backup/proc/1/environ", "cat /proc/1/environ.md", "cat /proc/1/environ/x", "cat ~/proc/1/environ",
    "cat ${ROOT}/proc/1/environ",
    # The name of a looked-up process is no flag letter.
    "ps -o pid,args -p $(pgrep node)",
    'ps -u"$USER" -o pid,args && cat app.py', "ps -oUSER,PID && cat app.py",
    # A here-document that feeds no shell is text, whatever it mentions.
    "cat <<EOF > notes.md\nCheck /proc/1/environ\nEOF\ncat app.py",
    "cat <<EOF > notes.md; bash run.sh; cat app.py\nCheck /proc/1/environ\nEOF",
    "bash run.sh; cat <<EOF > notes.md; cat app.py\nCheck /proc/1/environ\nEOF",
    "tee notes$((1+1)).md <<EOF > log.txt; cat app.py\nCheck /proc/1/environ\nEOF",
    # A search for the path, however the filter is invoked.
    "grep -rn /proc/self/environ", "grep -rn -A 3 /proc/self/environ", "git grep -n /proc/self/environ",
    "LANG=C grep -rn /proc/self/environ", "cd src\ngrep -rn /proc/self/environ",
    # ``export NAME=value`` on a later line of a script prints nothing.
    "cd repo\nexport NODE_ENV=test\ncat app.py",
])
def test_process_listings_without_environment_keep_source_preserving_policy(command):
    # ``ps -e`` selects every process; it prints no environment, so it keeps the code_file policy.
    text = "MAX_TOKENS = 100\nrun(APP_AUTH_MODE=password)\n"
    assert redact_terminal_output(text, command) == redact_terminal_output(text, "cat app.py")


LOWER_LINE = f"TF_VAR_cloudflare_api_token={SECRET}"
URL_LINE = "TF_VAR_api_base_url=https://api.example.com"


@pytest.mark.parametrize("command", ["env", "printenv", "ps eww -o command= -p 34048 | tr ' ' '\\n'"])
@pytest.mark.parametrize("line", [LOWER_LINE, f"app.db_password={SECRET}", f"api_key = {SECRET}"])
@pytest.mark.parametrize("before, after", [("", ""), (f"{URL_LINE}\n", ""), ("", f"\n{URL_LINE}"),
                                           (f"{URL_LINE}\n", f"\n{URL_LINE}\n")])
def test_a_url_on_another_line_does_not_unmask_a_lowercase_name(command, line, before, after):
    out = redact_terminal_output(f"{before}{line}{after}", command)
    assert SECRET not in out
    assert out == f"{before}{redact_terminal_output(line, command)}{after}"


def test_an_uppercase_name_stays_masked_beside_a_url_line():
    out = redact_terminal_output(f"{URL_LINE}\nCLOUDFLARE_API_TOKEN={SECRET}\n", "env")
    # Fully hidden, as without the URL line: the case-insensitive pass masks the head...tail of the upper-case one.
    assert out == f"{URL_LINE}\nCLOUDFLARE_API_TOKEN=***\n"


def test_url_lines_keep_their_policy_beside_a_masked_assignment():
    callback = "callback_url=https://app.example.com/cb?access_token=abc123xyz789abc123xyz&state=ok"
    out = redact_terminal_output(
        f"{callback}\n{LOWER_LINE}\ndatabase_url=postgresql://app:{PASSWORD}@db.example.com/app\n", "env")
    assert out.startswith(f"{callback}\n")  # round-trip query params pass through
    assert out.endswith("\ndatabase_url=postgresql://app:***@db.example.com/app\n")
    assert SECRET not in out


@pytest.mark.parametrize("prefix", ["", "export ", "5| "])
def test_a_bare_password_key_is_masked_beside_a_url_line(prefix):
    # No ``_`` before the keyword and no dot in the key: only the line-anchored config pass reads this one.
    out = redact_terminal_output(f"{URL_LINE}\n{prefix}password={SECRET}\n", "env")
    assert out == f"{URL_LINE}\n{prefix}password=h3N+qV...E0M=\n"


def test_a_value_on_the_line_below_its_key_is_masked_beside_a_url_line():
    assert redact_terminal_output(f"api_key=\n{SECRET}\n{URL_LINE}\n", "env") == f"api_key=***\n{URL_LINE}\n"


def test_a_url_on_the_line_below_an_empty_key_is_not_its_value():
    text = "api_key=\nhttps://api.example.com\n"
    assert redact_terminal_output(text, "env") == text


@pytest.mark.parametrize("name", ["TF_VAR_cloudflare_api_token", "password"])
def test_a_secret_file_read_masks_a_lowercase_name_beside_a_url_line(name):
    # The sentinel cannot be written back as a credential, unlike a head...tail mask (#35519).
    out = redact_sensitive_text(f"{URL_LINE}\n{name}={SECRET}\n", file_read=True, secret_file=True)
    assert out == f"{URL_LINE}\n{name}=«redacted-secret»\n"
