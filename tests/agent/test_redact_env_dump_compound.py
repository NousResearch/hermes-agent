"""Env dumps hidden inside compound commands / heredocs / os.environ printers.

Every value here is synthetic. The leak shapes come from real transcripts: an ``env | grep``
issued after a Python heredoc in the same terminal call, and a ``python -c`` loop printing
``NAME = value`` from ``os.environ``. Both fell back to ``code_file=True``, and the opaque
peer key came back in cleartext.
"""

import pytest

from agent.redact import is_env_dump_command, redact_terminal_output

FAKE_VALUE = "AbCdEfGh1234567890IjKlMnOpQrStUvWxYz0123456"
FAKE_LINE = f"HERMES_PEER_EXAMPLE_KEY={FAKE_VALUE}"


class TestCompoundEnvDumpDetection:
    @pytest.mark.parametrize(
        "command",
        [
            "env | grep -i HERMES_ | cut -c1-120",
            "cd /x; env | grep HERMES_",
            "true && printenv",
            "false || set",
            "echo a\nenv | grep KEY",
            # heredoc body precedes the dump; its unbalanced apostrophe must not swallow the rest
            "cd \"$TMPDIR\"; python - <<'EOF'\nimport sqlite3\nprint(\"it's\")\nEOF\nenv | grep -i HERMES_",
            "cat <<-EOF > f.txt\n\tdon't\n\tEOF\nexport -p",
            "python -c \"import os;[print(k,'=',v) for k,v in os.environ.items()]\"",
            "python -c 'import os; print(dict(os.environ))'",
            "node -e 'console.log(process.env)'",
            "perl -e 'print \"$_=$ENV{$_}\\n\" for keys %ENV'",
            "powershell -c \"Get-ChildItem env:\"",
            "pwsh -c 'gci Env:'",
            "python -c \"import os; print(os.getenv('HERMES_PEER_EXAMPLE_KEY'))\"",
        ],
    )
    def test_detected(self, command):
        assert is_env_dump_command(command)

    @pytest.mark.parametrize(
        "command",
        [
            "python app.py",
            "cat config.py",
            "printf 'TOKEN=x'",
            "echo 'env | grep KEY'",
            "grep -rn environ src/",
            "python - <<'EOF'\nprint('env')\nEOF",
            "",
            None,
        ],
    )
    def test_not_detected(self, command):
        assert not is_env_dump_command(command)


class TestCompoundEnvDumpRedaction:
    def test_env_after_heredoc_masks_value(self):
        cmd = "cd \"$TMPDIR\"; python - <<'EOF'\nprint(1)\nEOF\nenv | grep -i HERMES_ | cut -c1-120"
        assert FAKE_VALUE not in redact_terminal_output("x\n" + FAKE_LINE, cmd)

    def test_os_environ_printer_spaced_equals_masks_value(self):
        cmd = "python -c \"import os;[print(k,'=',v) for k,v in os.environ.items() if 'HERMES' in k]\""
        out = redact_terminal_output(FAKE_LINE.replace("=", " = "), cmd)
        assert FAKE_VALUE not in out
        assert out.startswith("HERMES_PEER_EXAMPLE_KEY = ")


class TestAllCapsSecretLineForcePass:
    """Second line of defence: the command was not recognised at all."""

    @pytest.mark.parametrize("sep", [" = ", ": ", " : ", "\t=\t"])
    def test_unknown_command_still_masks_all_caps_secret_line(self, sep):
        out = redact_terminal_output(f"HERMES_PEER_EXAMPLE_KEY{sep}{FAKE_VALUE}\n", "some_tool --dump")
        assert FAKE_VALUE not in out
        assert out.startswith(f"HERMES_PEER_EXAMPLE_KEY{sep}")

    @pytest.mark.parametrize(
        "line",
        [
            "MAX_TOKENS = 100",
            "TOKEN_COUNT: 4096",
            "KEYBOARD = AbCdEfGh1234567890IjKlMnOp",  # not a secret-named key
            "api_key = AbCdEfGh1234567890IjKlMnOp",  # not ALL_CAPS: source code stays readable
            'API_KEY = "AbCdEfGh1234567890IjKlMnOp"',  # quoted literal in source: code path decides
            "SECRET_NAME = short",  # value below the 20-char opaque floor
            "API_KEY = os.environ['X_API_KEY_VALUE_NAME']",
        ],
    )
    def test_leaves_code_and_short_values_alone(self, line):
        assert redact_terminal_output(line, "cat settings.py") == line

    def test_unspaced_assignment_in_source_read_stays_on_code_path(self):
        """Upstream contract (test_arbitrary_yaml_and_source_reads_stay_unredacted): KEY=value read
        from a project source/YAML file is left alone; only the spaced/colon dump shapes force."""
        line = "SERVICE_TOKEN=3JcQ1UzX9vQ2mL7pR4tY8wA1sD5fG6hJ2kSbn7Q0"
        assert redact_terminal_output(line, "cat /project/config.yaml") == line

    @pytest.mark.parametrize(
        "line",
        [
            "API_KEY = settings.SOME_LONG_ATTRIBUTE_NAME",  # dotted reference in source
            "AUTH_TOKEN = DEFAULT_PLACEHOLDER_TOKEN_NAME",  # constant name, not a value
            "SECRET_KEY = /etc/app/keys/secret_key_file.pem",  # path
            "SECRET_KEY = ./config/secret_key_file_path",
        ],
    )
    def test_references_are_not_values(self, line):
        assert redact_terminal_output(line, "cat settings.py") == line

    def test_force_pass_is_linear_on_large_output(self):
        import time

        blob = ("NOT_A_SECRET_LINE value " * 4 + "\n") * 20000 + "X" * 200000
        started = time.perf_counter()
        redact_terminal_output(blob, "some_tool")
        assert time.perf_counter() - started < 2.0
