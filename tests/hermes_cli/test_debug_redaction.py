"""Support-upload redaction of bare ``key=value`` secrets (hermes_cli.debug_redaction).

The System page's Debug share sends full logs to Nous, so a ``password=<v>`` mid-line in a log or in
the dump must lose its whole value, while ordinary log text that merely contains a secret-ish word
(``token_count``, ``max_tokens``, ``PWD=/path``) passes through untouched.
"""

import gzip
import json

import pytest

from hermes_cli.debug_redaction import redact_debug_support_text

V = "4f3c2b1a0e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b"

SECRET_LINES = [
    f"password={V}", f"password: {V}", f"Password = {V}", f"passwd={V}", f"pwd={V}",
    f"secret={V}", f"token={V}", f"api_key={V}", f"apikey={V}", f"api-key={V}", f"apiKey={V}",
    f"access_token={V}", f"refresh_token={V}", f"refresh-token: {V}", f"client_secret={V}",
    f"private_key={V}", f"secret_key={V}", f"passphrase: {V}",
    f'"password": "{V}"', f"'password': '{V}'", f'{{"secret":"{V}"}}', f"password='{V}'",
    f'password="{V}"', f"PASSWORD={V}", f"user_password={V}", f"smtp_password: {V}",
    f"auth.password={V}", f"x-password={V}", f"db_pwd={V}", f"oauth_client_secret={V}",
    f"WORKPROFILE agent.log password={V}", f"2026-12-11 INFO conn ok password={V} retries=3",
    f'cfg {{"api_key": "{V}", "token": "{V}"}}', f"login user=me pwd={V}",
    f"set password = '{V}'",
    f"['--header', 'x-acme-key', '{V}']", f"--header x-acme-key {V}", f"{{'x-acme-key': '{V}'}}", f"x-acme-key: Bearer {V}",
    f"GET /\\nx-acme-key={V}",
]

# Ordinary log text with a secret-ish word: the key is not a secret name (or the value is no
# secret), so the line must come out exactly as it went in.
KEEP_LINES = [
    "token_count=12", "tokens=500", "max_tokens=4096", "prompt_tokens: 1200", "password_reset=true",
    "token_type=bearer", "tokens_used: 77", "passwordless login enabled", "the password is required",
    "api_key_set: True", "token=None", "password=", "secret: ", "pwdump=off", "token: null",
    "has_token=false", "INFO token refresh ok in 120ms", "max_completion_tokens=8000",
    "token_budget: 9000", "PWD=/home/user/project", "token_count: 12 tokens=500", "tokenizer=cl100k",
    "secretary=bob", "pwd -P", "token_limit=4096",
    "input_tokens=10 output_tokens=20 cache_read_tokens=0", "secrets_dir=/run/secrets",
    "['--header', 'x-cache-key', 'app-v12']", "--header x-shard-key tenant-42", "{'x-kubernetes-patch-merge-key': 'name'}",
    "max-key=40",
]


@pytest.mark.parametrize("line", SECRET_LINES)
def test_secret_named_assignment_loses_its_whole_value(line):
    out = redact_debug_support_text(line)
    # Neither the value nor a head/tail preview of it survives.
    assert V not in out and V[:6] not in out and V[-4:] not in out, out


@pytest.mark.parametrize("line", [
    'INFO login password="cant guess this long passphrase" retries=3'.replace("cant", "can't"),
    "INFO login password='it\\'s a long passphrase' retries=3",
    'INFO login password="ab\\"cd long passphrase" retries=3',
    'INFO login secret: "long passphrase with \'quotes\'"',
    'INFO login password="long passphrase cut off by the log line',
])
def test_quoted_value_is_masked_to_its_own_closing_quote(line):
    out = redact_debug_support_text(line)
    assert "passphrase" not in out and "guess" not in out, out


@pytest.mark.parametrize("line", KEEP_LINES)
def test_ordinary_log_text_is_untouched(line):
    assert redact_debug_support_text(line) == line


@pytest.mark.parametrize("key", [
    "api%5Bkey%5D", "client%5Bsecret%5D", "access%5Btoken%5D", "x-amz%5Bsignature%5D", "access_token%5B0%5D",
])
def test_encoded_nested_url_key_is_masked(key):
    assert redact_debug_support_text(f"GET https://x.test/?{key}={V}&view=public") == f"GET https://x.test/?{key}=***&view=public"


def test_encoded_nested_public_url_key_is_untouched():
    text = "GET https://x.test/?token%5Bcount%5D=17&view=public"
    assert redact_debug_support_text(text) == text


def test_key_name_stays_readable():
    assert redact_debug_support_text(f"conn ok password={V} retries=3") == \
        "conn ok password=[REDACTED] retries=3"
    assert redact_debug_support_text(f'{{"secret": "{V}"}}') == '{"secret": "[REDACTED]"}'


# The reviewer's end-to-end probe: provider-shaped secrets planted in a SECONDARY profile's logs,
# .env and config, sent through the real System-page route (real collector + real run_dump);
# none may survive into the envelope uploaded to Nous, in any file.
# Assembled at runtime from fragments so the fixture is not a scannable key literal in the repo.
def _fake(*parts: str) -> str:
    return "".join(parts)


PLANTED = {
    "openrouter": _fake("sk-or-", "v1-", "0123456789abcdef" * 4),
    "anthropic": _fake("sk-ant-", "api03-", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789" * 2, "-AbCdEfAA"),
    "openai_proj": _fake("sk-", "proj-", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789AbCdEfGhIjKl"),
    "github": _fake("gh", "p_", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
    "aws": _fake("AKIA", "IOSFODNN7EXAMPLQ"),
    "slack": _fake("xo", "xb-", "123456789012-1234567890123-", "AbCdEfGhIjKlMnOpQrStUvWx"),
    "telegram": _fake("1234567890", ":", "AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsawQ"),
    "google": _fake("AIza", "SyA1b2C3d4E5f6G7h8I9j0KlMnOpQrStUvW"),
    "nous": _fake("sk-", "nous-", "9f8e7d6c5b4a39281706f5e4d3c2b1a0"),
    "hf": _fake("hf", "_", "AbCdEfGhIjKlMnOpQrStUvWxYz01234567"),
    "generic_hex": V,
}


def _planted_log(marker: str) -> str:
    s = PLANTED
    return "\n".join([
        f"{marker} plain openrouter {s['openrouter']}",
        f"{marker} Authorization: Bearer {s['anthropic']}",
        f'{marker} json {{"api_key": "{s["openai_proj"]}", "token": "{s["github"]}"}}',
        f"{marker} aws_access_key_id={s['aws']}",
        f"{marker} slack {s['slack']}",
        f"{marker} url https://api.telegram.org/bot{s['telegram']}/getUpdates",
        f"{marker} url https://generativelanguage.googleapis.com/v1/models?key={s['google']}",
        f"{marker} header x-api-key: {s['nous']}",
        f"{marker} hf {s['hf']}",
        f"{marker} password={s['generic_hex']}",
        f"{marker} proxy https://user:{s['generic_hex']}@proxy.example:8080",
    ]) + "\n"


def test_system_page_share_of_a_secondary_profile_leaks_no_planted_secret(
        _isolate_hermes_home, monkeypatch):
    from starlette.testclient import TestClient

    import hermes_cli.debug as dbg
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_constants import get_hermes_home

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    work = get_hermes_home() / "profiles" / "work"
    (work / "logs").mkdir(parents=True, exist_ok=True)
    for name in ("agent.log", "errors.log", "gateway.log"):
        (work / "logs" / name).write_text(_planted_log(f"WORKPROFILE {name}"))
    (work / ".env").write_text(
        f"OPENROUTER_API_KEY={PLANTED['openrouter']}\nANTHROPIC_API_KEY={PLANTED['anthropic']}\n"
        f"TELEGRAM_BOT_TOKEN={PLANTED['telegram']}\nGITHUB_TOKEN={PLANTED['github']}\n")
    (work / "config.yaml").write_text(
        "model:\n  provider: custom\n  base_url: https://api.example/v1\n"
        f"  api_key: {PLANTED['openai_proj']}\nfallback_providers:\n"
        f"  - {{provider: custom, base_url: 'https://user:{V}@x.example/v1', api_key: {PLANTED['hf']}}}\n")
    pastes, sent = [], []
    monkeypatch.setattr(dbg, "upload_to_pastebin", lambda c, expiry_days=1: pastes.append(c) or "x")
    monkeypatch.setattr(dbg, "_best_effort_sweep_expired_pastes", lambda: None)
    monkeypatch.setattr("hermes_cli.diagnostics_upload.share_to_nous",
                        lambda data: sent.append(data) or {"id": "diag-1"})

    r = client.post("/api/ops/debug-share?profile=work", json={"nous_consent": True})
    assert r.status_code == 200, r.text
    blob = json.dumps(json.loads(gzip.decompress(sent[0])))
    assert "WORKPROFILE" in blob and pastes == []
    leaked = {name: value for name, value in PLANTED.items() if value in blob or value[-16:] in blob}
    assert leaked == {}
