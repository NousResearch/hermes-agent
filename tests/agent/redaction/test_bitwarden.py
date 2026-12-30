"""Bitwarden Secrets Manager access tokens (``0.<uuid>.<client secret>:<key>``) are masked wherever they appear."""

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output

UUID = "6b1f0c3a-9d47-4e52-8a66-1c3b7f2d5e90"
SECRET = "Qn4Wd8Zk1Ry6" + "Tp3Mc7Vg2Lx9Hb5Js0"
KEY = "wGCdNOZhPpuj" + "Fi/nM+P5Ig=="
TOKEN = f"0.{UUID}.{SECRET}:{KEY}"


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("before, after", [
    # What ``echo "${BWS_ACCESS_TOKEN:+set}${BWS_ACCESS_TOKEN:-unset}"`` prints: no NAME= next to the value.
    ("BWS_ACCESS_TOKEN in shell env: set", "\n"), ("", "\n"), ('{"note": "', '"}'),
    ("RuntimeError: bws rejected access token ", " (401)"),
], ids=["glued", "bare", "json", "exception"])
@pytest.mark.parametrize("show", [
    lambda text: redact_terminal_output(text, "echo state"), lambda text: redact_sensitive_text(text),
    lambda text: redact_sensitive_text(text, file_read=True),
], ids=["terminal", "text", "file"])
@pytest.mark.parametrize("token", [TOKEN, TOKEN.split(":")[0]], ids=["whole", "without-key"])
def test_an_access_token_is_masked(before, after, show, token):
    out = show(before + token + after)
    assert SECRET not in out and KEY not in out and UUID not in out
    assert out.startswith(before) and out.endswith(after)


def test_a_file_read_gets_a_mask_that_cannot_be_written_back():
    assert redact_sensitive_text(f"token {TOKEN}", file_read=True) == "token «redacted-secret»"


@pytest.mark.parametrize("text", [
    "version 0.13.2, ratio 0.5, offset 0.0", f"secret id {UUID}", f"0.{UUID}", f"0.{UUID}.json", f"v1.0.{UUID}.tar.gz",
    f"backup-2026.10.{UUID}.20261230T180000Z.tar.gz", f"backup-0.{UUID}.20261230T180000Z.tar.gz",
    f"backup-0.{UUID}.2026-12-30T18-00-00Z.tar.gz", f"backup-0.{UUID}.20261230T180000123456Z.tar.gz", f"0.{UUID}.{'a1b2c3d4' * 5}", f"v2026.10.{UUID}.{'a1b2c3d4' * 5}",
])
def test_other_dotted_text_stays_as_it_is(text):
    assert redact_terminal_output(text, "cat report.txt") == text
    assert redact_sensitive_text(text) == text
