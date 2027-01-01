"""Credential-file value redaction: values from .env / .netrc / .pgpass / keys never in output."""
from __future__ import annotations

import pytest

from agent import credential_values as cv

TOKEN = "qq88ww77ee66rr55tt44"
NETRC_PW = "netrc_p4ssw0rd"
PGPASS_PW = "pg_super_secret_42"
GIT_PW = "git_pass_12345"
JSON_TOKEN = "tok_abcdef1234567890"
PEM_LINE = "MIIEowIBAAKCAQEA1234567890abcdefghijklmnopqrstuvwxyzABCDEFGH"


@pytest.fixture
def herm(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    (tmp_path / ".ssh").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cv.forget_credential_values()
    yield home
    cv.forget_credential_values()


def test_env_value_is_redacted_bare(herm):
    (herm / ".env").write_text(f"GITEA_TOKEN={TOKEN}\n", encoding="utf-8")
    cv.forget_credential_values()
    out = cv.redact_credential_values(f"wert: {TOKEN} ende")
    assert TOKEN not in out
    assert cv.PLACEHOLDER in out
    assert cv.contains_credential_value(f"x{TOKEN}x") is True


def test_terminal_output_scrubs_bare_value(herm):
    from agent.redact import redact_terminal_output

    (herm / ".env").write_text(f"GITEA_TOKEN={TOKEN}\n", encoding="utf-8")
    cv.forget_credential_values()
    out = redact_terminal_output(f"{TOKEN}\n", "sed -n 's/^GITEA_TOKEN=//p' .env")
    assert TOKEN not in out
    assert cv.PLACEHOLDER in out


def test_netrc_password(herm, tmp_path):
    (tmp_path / ".netrc").write_text(
        f"machine git.example login alice password {NETRC_PW}\n", encoding="utf-8")
    cv.forget_credential_values()
    out = cv.redact_credential_values(f"login alice password {NETRC_PW}")
    assert NETRC_PW not in out


def test_pgpass_password(herm, tmp_path):
    (tmp_path / ".pgpass").write_text(
        f"db.example:5432:*:postgres:{PGPASS_PW}\n", encoding="utf-8")
    cv.forget_credential_values()
    out = cv.redact_credential_values(f"PGPASSWORD={PGPASS_PW}")
    assert PGPASS_PW not in out


def test_git_credentials(herm, tmp_path):
    (tmp_path / ".git-credentials").write_text(
        f"https://user:{GIT_PW}@git.example\n", encoding="utf-8")
    cv.forget_credential_values()
    out = cv.redact_credential_values(f"clone https://user:{GIT_PW}@git.example")
    assert GIT_PW not in out


def test_auth_json_token(herm):
    (herm / "auth.json").write_text(
        f'{{"tokens": {{"access_token": "{JSON_TOKEN}"}}}}', encoding="utf-8")
    cv.forget_credential_values()
    out = cv.redact_credential_values(f"token {JSON_TOKEN}")
    assert JSON_TOKEN not in out


def test_ssh_private_key_line_fragment(herm, tmp_path):
    pem = ("-----BEGIN OPENSSH PRIVATE KEY-----\n"
           f"{PEM_LINE}\n"
           "-----END OPENSSH PRIVATE KEY-----\n")
    (tmp_path / ".ssh" / "id_ed25519").write_text(pem, encoding="utf-8")
    cv.forget_credential_values()
    out = cv.redact_credential_values(f"zeile: {PEM_LINE} ende")
    assert PEM_LINE not in out


def test_short_or_word_values_untouched(herm):
    (herm / ".env").write_text("SHORT_TOKEN=abc\nGITEA_TOKEN=changeme\n", encoding="utf-8")
    cv.forget_credential_values()
    assert cv.redact_credential_values("abc changeme") == "abc changeme"


def test_setting_disables(herm):
    (herm / ".env").write_text(f"GITEA_TOKEN={TOKEN}\n", encoding="utf-8")
    (herm / "config.yaml").write_text("security:\n  redact_secret_files: false\n", encoding="utf-8")
    cv.forget_credential_values()
    assert cv.redact_credential_values(f"wert {TOKEN}") == f"wert {TOKEN}"


def test_extra_glob_pattern(herm, tmp_path):
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "creds.txt").write_text("api_token = extra_secret_value_99\n", encoding="utf-8")
    (herm / "config.yaml").write_text(
        f"security:\n  secret_file_patterns:\n    - '{extra}/**.txt'\n", encoding="utf-8")
    cv.forget_credential_values()
    out = cv.redact_credential_values("w extra_secret_value_99")
    assert "extra_secret_value_99" not in out


def test_hold_suffix_and_bytes_contract(herm):
    (herm / ".env").write_text(f"GITEA_TOKEN={TOKEN}\n", encoding="utf-8")
    cv.forget_credential_values()
    assert cv.hold_suffix_length("x" + TOKEN[:5]) == 5
    raw = b"kein secret hier"
    assert cv.redact_credential_bytes(raw) is raw
    assert cv.redact_credential_bytes(f"a {TOKEN} b".encode()) == f"a {cv.PLACEHOLDER} b".encode()


def test_public_key_blocks_are_not_registered(herm, tmp_path):
    cert_body = "MIICaTCCAdKgAwIBAgIJAJ0" + "1234567890abcdef" * 3
    pub = f"-----BEGIN PUBLIC KEY-----\n{cert_body}\n-----END PUBLIC KEY-----\n"
    cert = f"-----BEGIN CERTIFICATE-----\n{cert_body}\n-----END CERTIFICATE-----\n"
    (tmp_path / ".ssh" / "server.pem").write_text(pub + cert, encoding="utf-8")
    cv.forget_credential_values()
    assert cv.credential_values() == ()
    assert cv.redact_credential_values(cert_body) == cert_body


def test_encrypted_private_key_block_is_registered(herm, tmp_path):
    key_body = "MIIFHjCCBAagAwIBAgIEAJ" + "Zx9Qw7Er5Ty2Ui8Op4Lm6Nc0" * 2
    block = f"-----BEGIN ENCRYPTED PRIVATE KEY-----\n{key_body}\n-----END ENCRYPTED PRIVATE KEY-----\n"
    (tmp_path / ".ssh" / "key.pem").write_text(block, encoding="utf-8")
    cv.forget_credential_values()
    out = cv.redact_credential_values(f"x {key_body} y")
    assert key_body not in out
