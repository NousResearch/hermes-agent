"""A profile's own ``.env`` / ``.op.env`` values are masked by exact value on every egress path.

Regression: a failing ``mock.assert_not_called()`` printed a ``subprocess.run`` call carrying
``env=os.environ``. Only values with a known vendor shape were masked; every opaque ``.env``
credential (a cloud API token, a personal access token, an app secret) reached the model and the
session store verbatim, because only external secret sources fed the exact-value registry.
"""

from __future__ import annotations

import base64
import logging
import os
from contextlib import contextmanager
from unittest import mock
from urllib.parse import quote

import pytest

from agent import redact_secret_sources
from agent.context_compressor import _redact_compaction_text
from agent.redact import RedactingFormatter, redact_sensitive_text, redact_terminal_output
from agent.redaction.exact_stream import redact_exact_values
from agent.tool_dispatch_helpers import make_tool_result_message
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

CANARY = "cnry7Zq8xV2mPw7Lk4Rt9Hs"  # opaque: no vendor prefix, so no shape pass knows it
MARK = redact_secret_sources.REDACTED_SECRET_SOURCE_VALUE


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(redact_secret_sources, "_VALUES_BY_HOME", {})
    monkeypatch.setattr(redact_secret_sources, "_DOTENV_STAMPS", {}, raising=False)


@contextmanager
def _profile(home):
    token = set_hermes_home_override(str(home))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _home(tmp_path, name, env: str | bytes):
    home = tmp_path / name
    home.mkdir()
    (home / ".env").write_bytes(env.encode() if isinstance(env, str) else env)
    return home


def _incident_dump(env: dict[str, str]) -> str:
    """The text the incident printed: a mock's call list with the full environment."""
    run = mock.MagicMock(name="run")
    run(["/usr/bin/tool", "--version"], capture_output=True, env=env)
    with pytest.raises(AssertionError) as exc:
        run.assert_not_called()
    return str(exc.value)


def test_env_dump_from_a_mock_call_repr_never_reaches_the_tool_result(tmp_path):
    home = _home(tmp_path, "a", f"FAKE_API_KEY={CANARY}\nAWS_REGION=eu-central-1\nPROJECT_DIR=/srv/app\n")
    env = {"FAKE_API_KEY": CANARY, "AWS_REGION": "eu-central-1", "PROJECT_DIR": "/srv/app"}
    dump = _incident_dump(env)
    assert CANARY in dump
    encoded = f"\nb64={base64.b64encode(CANARY.encode()).decode()} url=https://x.test/?k={quote(CANARY)}"
    with _profile(home):
        shown = redact_terminal_output(dump + encoded, command="python3 -m pytest")
        content = make_tool_result_message("terminal", shown, "call_1")["content"]
        assert CANARY not in content and MARK in content
        assert base64.b64encode(CANARY.encode()).decode()[:16] not in content
        assert "eu-central-1" in content and "/srv/app" in content
        # Every other way a tool result leaves the turn: MCP content lists, truncation, compaction, logs.
        mcp = make_tool_result_message("mcp_x_run", [{"type": "text", "text": dump}], "call_2")
        assert CANARY not in mcp["content"][0]["text"]
        assert CANARY not in redact_exact_values(dump)
        assert CANARY not in _redact_compaction_text(f"Summary: the run printed {dump}")
        record = logging.LogRecord("gateway", logging.WARNING, __file__, 1, "tool failed: %s", (dump,), None)
        assert CANARY not in RedactingFormatter("%(message)s").format(record)


def test_dotenv_syntax_forms_register_the_value_the_process_env_holds(tmp_path):
    pem = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\nBKcwggSjAgEAAoIBAQC7\n-----END PRIVATE KEY-----"
    env = (f"export EXPORTED_TOKEN=exp0rtedVal9xQ\r\n"
           f"QUOTED_SECRET=\"qu0ted val#9x\"\r\n"
           f"COMMENTED_API_KEY=c0mmentedV4lue # rotate monthly\n"
           f"SERVICE_KEY='{pem}'\n"
           f"SHORT_TOKEN=abc12\nEMPTY_TOKEN=\nREF_TOKEN=${{EXPORTED_TOKEN}}\n")
    home = _home(tmp_path, "a", env.encode())
    with _profile(home):
        for value in ("exp0rtedVal9xQ", "qu0ted val#9x", "c0mmentedV4lue", "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC"):
            assert value not in redact_sensitive_text(f"x {value} y"), value
        assert "rotate monthly" in redact_sensitive_text("rotate monthly")
        assert "abc12" in redact_secret_sources.redact_secret_source_values("abc12")  # under 8 chars
        assert "${EXPORTED_TOKEN}" in redact_secret_sources.redact_secret_source_values("${EXPORTED_TOKEN}")


def test_ordinary_settings_in_dotenv_stay_readable(tmp_path):
    settings = {"AWS_REGION": "eu-central-1", "TERMINAL_CWD": "/home/user/projects", "FB_PAGE_ID": "123456789012345",
                "AUTH_MODE": "password", "MODEL": "claude-opus-4-5", "R2_ENDPOINT": "https://abc.r2.example.com"}
    home = _home(tmp_path, "a", "".join(f"{k}={v}\n" for k, v in settings.items()))
    text = " ".join(settings.values())
    with _profile(home):
        assert redact_secret_sources.redact_secret_source_values(text) == text


def test_profiles_never_share_dotenv_values(tmp_path):
    home_a = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\n")
    home_b = _home(tmp_path, "b", "OTHER_TOKEN=b0nlyS3cretValue9\n")
    with _profile(home_a):
        assert CANARY not in redact_sensitive_text(CANARY)
        assert "b0nlyS3cretValue9" in redact_secret_sources.redact_secret_source_values("b0nlyS3cretValue9")
    with _profile(home_b):
        assert CANARY in redact_secret_sources.redact_secret_source_values(CANARY)
        assert "b0nlyS3cretValue9" not in redact_sensitive_text("b0nlyS3cretValue9")


def test_an_edited_dotenv_drops_removed_values_and_masks_changed_ones(tmp_path):
    home = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\nGONE_TOKEN=g0neS3cretValue9\n")
    with _profile(home):
        assert redact_secret_sources.redact_secret_source_values(f"{CANARY} g0neS3cretValue9") == f"{MARK} {MARK}"
        (home / ".env").write_text("VENDOR_TOKEN=r0tatedS3cretValue77\n")  # different size: a new stat
        assert redact_secret_sources.redact_secret_source_values(f"{CANARY} g0neS3cretValue9 r0tatedS3cretValue77") \
            == f"{CANARY} g0neS3cretValue9 {MARK}"


def test_the_op_env_bootstrap_token_is_masked(tmp_path):
    home = _home(tmp_path, "a", "")
    (home / ".op.env").write_text(f"OP_SERVICE_ACCOUNT_TOKEN=ops_{CANARY}\n")
    with _profile(home):
        assert CANARY not in redact_sensitive_text(f"token ops_{CANARY}")


def test_malformed_lines_warn_by_line_number_only(tmp_path, caplog):
    home = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\nthis line is half a s3cretValue\n")
    with _profile(home), caplog.at_level(logging.WARNING, logger=redact_secret_sources.__name__):
        assert CANARY not in redact_sensitive_text(CANARY)
    assert "lines 2" in caplog.text and "s3cretValue" not in caplog.text and CANARY not in caplog.text


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a 000 file")
def test_an_unreadable_dotenv_warns_and_keeps_what_it_last_published(tmp_path, caplog):
    home = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\n")
    env = home / ".env"
    with _profile(home):
        assert CANARY not in redact_sensitive_text(CANARY)
        env.chmod(0)
        try:
            with caplog.at_level(logging.WARNING, logger=redact_secret_sources.__name__):
                assert CANARY not in redact_sensitive_text(CANARY)  # the process env still holds it
        finally:
            env.chmod(0o600)
    assert "Cannot read" in caplog.text and CANARY not in caplog.text


def test_the_redact_secrets_opt_out_also_covers_dotenv_values(tmp_path, monkeypatch):
    import agent.redact

    home = _home(tmp_path, "a", f"VENDOR_TOKEN={CANARY}\n")
    monkeypatch.setattr(agent.redact, "_redact_enabled", lambda: False)
    with _profile(home):
        assert CANARY in redact_secret_sources.redact_secret_source_values(CANARY)


def test_the_placeholder_cannot_be_saved_back_into_dotenv(tmp_path, monkeypatch):
    from hermes_cli.config import save_env_value

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="redacted"):
        save_env_value("VENDOR_TOKEN", MARK)
