"""A URL keeps its parameters readable on its own line; it does not unmask the settings around it."""

import time

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output

SECRET = "Zx9Qm2Lp" + "7Rt4Wv8N"
URL = "RELAY=wss://relay.example:11011/x"


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("show", [
    lambda text: redact_terminal_output(text, "env"), lambda text: redact_terminal_output(text, "cat .env"),
    lambda text: redact_sensitive_text(text, force=True), lambda text: redact_sensitive_text(text, file_read=True, secret_file=True),
], ids=["env", "secret-file", "text", "file-tool"])
@pytest.mark.parametrize("line", [
    f"db_password={SECRET}", f"password={SECRET}", f"spring.datasource.password={SECRET}", f'network_secret = "{SECRET}"',
    f'db.password = "{SECRET[:8]} {SECRET[8:]}"', f"password: {SECRET}",
], ids=["lower", "anchored", "dotted", "spaced", "quoted-words", "yaml"])
@pytest.mark.parametrize("layout", ["{url}\n{line}\n", "{line}\n{url}\n", "{url}\r\n{line}\r\n{url}\r\n", "{url}?tls=1\n{line}"],
                         ids=["after", "before", "between-crlf", "after-query"])
def test_a_setting_next_to_a_url_line_is_masked(show, line, layout):
    out = show(layout.format(url=URL, line=line))
    assert SECRET not in out and SECRET[8:] not in out
    assert URL in out


@pytest.mark.parametrize("text", [
    "GET https://api.example.com/v1?token=abc123xyz789&key=xyz",
    "open https://auth.example/cb?user_token=abc123xyz789\nthen continue",
    # A sign-in link wrapped by the terminal, at any place.
    "https://auth.example/authorize?client=desktop&\nauth_token=abc123xyz789\nPress Enter",
    "https://auth.example/authorize?client=desk\ntop&auth_token=abc123xyz789",
    "https://auth.example/authorize?client=desktop&sco\npe=a&\nauth_token=abc123xyz789",
    "https://auth.example/authorize?client=desktop&\r\nauth_token=abc123xyz789\r\n",
    "  https://auth.example/authorize?client=desktop&\n  scope=read&\n  user_token=abc123xyz789",
    "https://downloads.example.com/customers/northwind/december/\nreport.pdf?expires=3600&auth_token=abc123xyz789",
    "https://downloads.example.com/customers/northwind/december/\nreport.pdf?auth_token=abc123xyz789",
    "https://accounts.example.com/reset?user=alice.example&lang=en&source=mail&reset_\ntoken=abc123xyz789",
])
def test_the_parameters_of_a_link_stay_readable(text):
    assert redact_sensitive_text(text) == text


@pytest.mark.parametrize("url", [
    "SAS_URL=https://acct.blob.example/c?sv=1&sig=ZXhhbXBsZQ==", "NEXT_URL=https://relay.example/login?next=",
    "Did you open https://relay.example/s?", "RELAY=https://relay.example/x?raw", "see https://relay.example/x#install",
    "# https://docs.example.org/spring-boot/appendix/application-properties/index.html#application-properties.data",
])
@pytest.mark.parametrize("value", [SECRET, SECRET + "==", SECRET[:8] + "&" + SECRET[8:]])
def test_settings_below_a_link_are_masked(url, value):
    out = redact_sensitive_text(f"{url}\ndb_password={value}\napi_token={value}\n")
    assert out.startswith(url + "\n") and SECRET[8:] not in out


def test_both_words_of_a_quoted_value_are_masked():
    assert redact_sensitive_text(f'{URL}\ndb_password = "{SECRET[:8]} {SECRET[8:]}"') == f'{URL}\ndb_password = "***"'


def test_a_line_full_of_links_is_read_in_one_pass():
    line = '"api_key":"","urls":[' + ",".join(f'"https://a.example/p{i}?x=1"' for i in range(4_000)) + "] end"
    start = time.perf_counter()
    assert redact_sensitive_text(f"{line}\ndb_password={SECRET}") == f"{line}\ndb_password=***"
    assert time.perf_counter() - start < 5


def test_a_rule_that_spans_lines_still_sees_them_together():
    text = f"{URL}\ndb_password=\n{SECRET}\n"
    without_url = redact_sensitive_text(f"db_password=\n{SECRET}\n")
    assert redact_sensitive_text(text) == f"{URL}\n{without_url}"
