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
    # Pieces between the first line and the token that hold no parameter of their own.
    "https://auth.example/authorize/step\n/one/two/three/four\n/five/six?x=1&user_token=abc123xyz789",
    "  https://auth.example/authorize/step\n  /one/two/three/four\n  /five/six?x=1&user_token=abc123xyz789",
    "https://auth.example/authorize?x=1\n23456789\n&user_token=abc123xyz789",
    "https://auth.example/authorize?sig=ab\nc==&user_token=abc123xyz789",
    "https://auth.example\n/v1/redirect:login?user_token=abc123xyz789",
    "https://auth.example/authorize?client=desktop\n&download&user_token=abc123xyz789",
    "\x1b[36mhttps://auth.example/authorize?client=desktop&\x1b[0m\nuser_token=abc123xyz789",
    "https://auth.example/authorize?client=desktop&  \nuser_token=abc123xyz789",
    "https://auth.example/authorize?client=desktop&sco\npe=a&  \nuser_token=abc123xyz789",
    "https://auth.example.com/callback/fin\nish#state=abcdef&token_type=bearer&access_token=abc123xyz789",
    "https://auth.example.com/callback\n#state=abcdef&token_type=bearer&access_token=abc123xyz789",
    "https://auth.example.com/portal\n/#/invite?lang=en&access_token=abc123xyz789",
    "https://sso\n.auth.example.com:8443/authorize?client=desktop&user_token=abc123xyz789",
    "https://auth.exam\nple.com:8443/authorize?client=desktop&user_token=abc123xyz789",
    "https://auth.example/authorize?scope=re\nad:user&user_token=abc123xyz789",
    "https://auth.example/authorize?client=desktop&re\ndirect_uri=http://localhost:8085/cb&scope=openid&\nuser_token=abc123xyz789",
    # A narrow terminal, known from two lines of one width.
    "https://auth.example/authorize/step\n/one/two/three/four?x=1&mode=aaa&us\ner_token=abc123xyz789",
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


LONG_FLAG = "https://hooks.example.com/services/northwind/platform/callback?mode=fast&debug"


@pytest.mark.parametrize("text", [
    f"{URL}\ndb_password={SECRET}&", f"{URL}\ndb_password={SECRET}&mode=1", f"{URL}?tls=1\ndb_password={SECRET}&",
    f"curl https://api.example/ping&\ndb_password={SECRET}", f"curl https://api.example/ping&\npassword: {SECRET}",
    f"{URL}?tls=1&\npassword: {SECRET}", f"{URL}?tls=1&\nspring.datasource.password={SECRET}",
    f"{LONG_FLAG}\npassword: {SECRET}", f"{LONG_FLAG}\nspring.datasource.password={SECRET}",
    f"{URL}\ndb_password=abc?k={SECRET}", f"{URL}?tls=1\npassword:{SECRET}\n&x=1",
    f"curl https://api.example/ping&\ndb_password={SECRET}&mode=1", f"{URL}?tls=1\nmode=fast&\ndb_password={SECRET}",
    f"+{URL}?tls=1\n+db_password={SECRET}&mode&1", f"+{URL}?tls=1\n+#db_password={SECRET}",
    f"a.env:1:{URL}?tls=1\na.env:2:mode=fast\na.env:3:db_password={SECRET}&",
    f"{URL}\ndb_password=\n{SECRET[:8]}?{SECRET[8:]}", f"{URL}?tls=1\n#mode=fast\n#db_password={SECRET}&",
    f"https://dl.example/file?download\n{'0a1b2c3d' * 8}\ndb_password={SECRET}",
])
def test_a_setting_is_not_taken_for_the_rest_of_a_link(text):
    out = redact_sensitive_text(text)
    assert SECRET not in out and SECRET[8:] not in out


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
