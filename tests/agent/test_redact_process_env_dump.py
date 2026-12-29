"""A running process's environment printed by ``ps e`` / ``ps -E`` / ``/proc/<pid>/environ``.

Field shape: an agent inspecting a launchd/systemd service runs
``ps eww -o command= -p <pid> | tr ' ' '\\n' | grep -E '^APP_'`` to check which variables the
service got. The output is ``NAME=value`` lines, exactly what ``env`` prints, but the command is
not an env dump to ``is_env_dump_command``, so a prefix-less secret under a secret-named
variable reached the tool result and the session store verbatim.
"""

import pytest

from agent.redact import redact_terminal_output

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
])
def test_process_env_lines_mask_secret_named_values(command):
    out = redact_terminal_output(ENV_LINES, command)
    assert PASSWORD not in out
    assert SECRET not in out
    assert "APP_BASIC_AUTH_PASSWORD=" in out and "XPC_SERVICE_NAME=0" in out  # names stay readable


def test_one_line_ps_environment_masks_secret_named_values():
    line = f"/usr/bin/python3 -m app serve HOME=/srv/app APP_BASIC_AUTH_PASSWORD={PASSWORD} APP_BASIC_AUTH_SECRET={SECRET} XPC_SERVICE_NAME=0\n"
    out = redact_terminal_output(line, "ps eww -o command= -p 34048")
    assert PASSWORD not in out
    assert SECRET not in out


def test_combined_macos_flags_print_the_environment():
    line = f"/usr/bin/python3 -m app serve HOME=/srv/app APP_BASIC_AUTH_PASSWORD={PASSWORD} XPC_SERVICE_NAME=0\n"
    assert PASSWORD not in redact_terminal_output(line, "ps -Eww -o command= -p 34048")


def test_process_environment_is_redacted_exactly_like_env():
    mixed = ENV_LINES + "MAX_TOKENS=100\nAPP_AUTH_MODE=password\n"
    expected = redact_terminal_output(mixed, "env")
    assert "MAX_TOKENS=100" in expected
    assert redact_terminal_output(mixed, "ps eww -o command= -p 1 | tr ' ' '\\n'") == expected
    assert redact_terminal_output(mixed, "cat /proc/1/environ | tr '\\0' '\\n'") == expected


@pytest.mark.parametrize("command", ["ps -ef | grep app", "ps aux", "ps -o command= -p 1", "cat /proc/1/status"])
def test_process_listings_without_environment_keep_source_preserving_policy(command):
    # ``ps -e`` selects every process; it prints no environment, so it keeps the code_file policy.
    text = "MAX_TOKENS = 100\nrun(APP_AUTH_MODE=password)\n"
    assert redact_terminal_output(text, command) == redact_terminal_output(text, "cat app.py")
