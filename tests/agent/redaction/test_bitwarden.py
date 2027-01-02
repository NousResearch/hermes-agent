"""Bitwarden Secrets Manager access tokens (``0.<uuid>.<client secret>:<key>``) are masked wherever they appear."""

from urllib.parse import quote

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output

UUID = "6b1f0c3a-9d47-4e52-8a66-1c3b7f2d5e90"
SECRET = "Qn4Wd8Zk1Ry6" + "Tp3Mc7Vg2Lx9Hb5Js0"
KEY = "wGCdNOZhPpuj" + "Fi/nM+P5Ig=="
TOKEN = f"0.{UUID}.{SECRET}:{KEY}"


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


SHOWN = pytest.mark.parametrize("show", [
    lambda text: redact_terminal_output(text, "echo state"), lambda text: redact_sensitive_text(text),
    lambda text: redact_sensitive_text(text, file_read=True),
], ids=["terminal", "text", "file"])


@pytest.mark.parametrize("before, after", [
    # What ``echo "${BWS_ACCESS_TOKEN:+set}${BWS_ACCESS_TOKEN:-unset}"`` prints: no NAME= next to the value.
    ("BWS_ACCESS_TOKEN in shell env: set", "\n"), ("", "\n"), ('{"note": "', '"}'),
    ("RuntimeError: bws rejected access token ", " (401)"),
    ("GET /search?q=Bearer%20", " 200"), ("q=%22", "%22"), ("exit 94", "\n"), ("value.", "\n"),
], ids=["glued", "bare", "json", "exception", "encoded-space", "encoded-quote", "digit", "dot"])
@SHOWN
@pytest.mark.parametrize("token", [TOKEN, TOKEN.split(":")[0], TOKEN.rstrip("=")], ids=["whole", "without-key", "without-padding"])
def test_an_access_token_is_masked(before, after, show, token):
    out = show(before + token + after)
    assert SECRET not in out and KEY[:12] not in out and UUID not in out
    assert out.startswith(before) and out.endswith(after)


@pytest.mark.parametrize("token", [
    f"0.{UUID}.{SECRET}:{quote(KEY, safe='')}", quote(TOKEN.rstrip("="), safe=""), quote(TOKEN, safe=""), quote(TOKEN, safe="").replace("%3A", "%3a").replace("%2F", "%2f"),
], ids=["key", "without-padding", "colon-and-key", "lower-case"])
@SHOWN
def test_a_percent_encoded_token_is_masked_to_the_end_of_its_key(show, token):
    out = show(f"GET /login?next=Bearer%20{token}&page=2")
    assert SECRET not in out and UUID not in out and token[-12:] not in out and KEY[:12] not in out
    assert out.startswith("GET /login?next=") and out.endswith("&page=2")


@pytest.mark.parametrize("eol", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("token", [TOKEN, quote(TOKEN, safe="")], ids=["whole", "encoded"])
@SHOWN
def test_a_token_wrapped_at_any_column_is_masked_and_the_next_line_stays(show, token, eol):
    for width in range(1, len(token)):
        wrapped = eol.join(token[i:i + width] for i in range(0, len(token), width))
        assert show(f"token {wrapped}{eol}next line") == show(f"token {token}{eol}next line"), width
    keyless = TOKEN.split(":")[0]
    for shown in (token, keyless, keyless.replace(SECRET, eol + SECRET)):
        out = show(f"token {shown}{eol}next line")
        assert SECRET not in out and out.endswith(f"{eol}next line")


def test_a_file_read_gets_a_mask_that_cannot_be_written_back():
    assert redact_sensitive_text(f"token {TOKEN}", file_read=True) == "token «redacted-secret»"


@pytest.mark.parametrize("text", [
    "version 0.13.2, ratio 0.5, offset 0.0", f"secret id {UUID}", f"0.{UUID}", f"0.{UUID}.json", f"v1.0.{UUID}.tar.gz",
    f"backup-2026.10.{UUID}.20261230T180000Z.tar.gz", f"backup-0.{UUID}.20261230T180000Z.tar.gz",
    f"backup-0.{UUID}.2026-12-30T18-00-00Z.tar.gz", f"backup-0.{UUID}.20261230T180000123456Z.tar.gz", f"0.{UUID}.{'a1b2c3d4' * 5}", f"v2026.10.{UUID}.{'a1b2c3d4' * 5}",
    f"-v /data/backup-0.{UUID}.20261230T180000Z:/var/lib/postgresql/data", f"image: build-0.{UUID}.a1b2c3d4e5f67890:production-amd64",
    f"backup-0.{UUID}.20261230T180000Z\nconfig\nmanifest\n", f"image: build-0.{UUID}.a1b2c3d4e5f67890\nconfigurations:\n",
    f"Restoring /srv/backup-0.{UUID}.20261230T180000Z\r\nAuthentication failed for user postgres\n",
    f"0.{UUID}\n0.{UUID}.json\n0.{UUID}.20261230T180000Z\nREADME.md",
])
def test_other_dotted_text_stays_as_it_is(text):
    assert redact_terminal_output(text, "cat report.txt") == text
    assert redact_sensitive_text(text) == text
