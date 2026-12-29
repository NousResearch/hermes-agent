"""`.env` values must survive being sourced by a shell, not only being parsed by Hermes.

Credential helpers wrap the file as `set -euo pipefail; source ~/.hermes/.env`: there an
unquoted `$NAME` is expanded (an unset name aborts the helper outright) and an unquoted
backtick RUNS the inner command, storing its output as the secret. `#`, quotes and whitespace
were already quoted by `_quote_env_value`; `$` and backtick were not.
"""

import os
import shutil
import subprocess
from unittest.mock import patch

import pytest
from dotenv import dotenv_values

from hermes_cli.config import load_env, save_env_value


@pytest.mark.parametrize(
    "token",
    [
        "pw" + "$" + "Qr123",  # `$NAME` is expanded by a sourcing shell; fatal under `set -u`
        "run" + chr(96) + "id" + chr(96),  # backtick runs the inner command — silent corruption
        "sp ace $(id)",  # whitespace alone took the double-quote form, where `$(...)` still runs
        "abc;id",  # the rest of the value is a second command
        "https://hooks.example/x?a=1&b=2",  # `&` backgrounds the assignment, so the name stays unset
        "a|b",
        "a<b",
        "a>b",
        "a(b",
        "a)b",
        "a\\$b",  # a lone backslash is literal in both readers
    ],
)
def test_save_env_value_quotes_shell_special_characters(tmp_path, token):
    """Writer-side only: such a value takes the single-quote (literal) form, which
    `parse_dotenv_text`, python-dotenv and a shell all read verbatim, so the parser dialect
    is untouched. A value that also holds a single quote keeps the double-quote form; escaping
    `$`/backtick there is a `_parse_env_value` contract change and deliberately out of scope.
    """
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}, clear=False):
        os.environ.pop("SOME_SECRET", None)
        save_env_value("SOME_SECRET", token)

        env_path = tmp_path / ".env"
        line = next(
            ln
            for ln in env_path.read_text(encoding="utf-8").splitlines()
            if ln.startswith("SOME_SECRET=")
        )
        assert line == f"SOME_SECRET='{token}'"
        assert dotenv_values(str(env_path))["SOME_SECRET"] == token
        assert load_env()["SOME_SECRET"] == token

    if shutil.which("bash"):
        sourced = subprocess.run(
            ["bash", "-c", f"set -euo pipefail; source {env_path}; printf %s \"$SOME_SECRET\""],
            capture_output=True,
            check=False,
            text=True,
        )
        assert sourced.returncode == 0, sourced.stderr
        assert sourced.stdout == token


@pytest.mark.parametrize(
    ("value", "line"),
    [
        # Hermes and a sourcing shell both expand a template; quoting would hide it from the shell.
        ("${SOME_BASE}/v1", "SOME_SECRET=${SOME_BASE}/v1"),
        ("${SOME_BASE:-http://localhost:1}/v1", "SOME_SECRET=${SOME_BASE:-http://localhost:1}/v1"),
        ("${SOME_URL:-https://h/x?a=1&b=(2)}", "SOME_SECRET=${SOME_URL:-https://h/x?a=1&b=(2)}"),
        # `;` and parentheses are inert in the double quotes a space already brings.
        ("${SOME_BASE} (prod);", 'SOME_SECRET="${SOME_BASE} (prod);"'),
        # Unquoted, a shell reads `\$` as a plain dollar, so the default is not a default there.
        ("\\${SOME_BASE:-a;id}", "SOME_SECRET='\\${SOME_BASE:-a;id}'"),
        # Except where bash would run a process substitution in the default.
        ("${SOME_BASE:-<(id)}", "SOME_SECRET='${SOME_BASE:-<(id)}'"),
        # python-dotenv unescapes these inside single quotes, so they would not read back.
        ("a\\\\b$c", "SOME_SECRET=a\\\\b$c"),
        ("a$b\\", "SOME_SECRET=a$b\\"),
        ("a$b'c", "SOME_SECRET=\"a$b'c\""),
        ("plain-token_1.2", "SOME_SECRET=plain-token_1.2"),
    ],
)
def test_values_single_quotes_would_change_keep_their_form(tmp_path, value, line):
    env_path = tmp_path / ".env"
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}, clear=False):
        save_env_value("SOME_SECRET", value)
        assert env_path.read_text(encoding="utf-8").splitlines() == [line]
        assert load_env()["SOME_SECRET"] == value
