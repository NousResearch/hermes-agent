"""Non-secret shapes the redactor must leave byte-identical (#142574).

Each false positive here rewrote content an agent then copied back into files; the
positive controls pin that the narrowed rules still mask real credentials.
"""

import pytest

from agent.redact import redact_derived_text, redact_for_egress, redact_sensitive_text


@pytest.mark.parametrize("text", [
    "redact_secrets: true",
    "  redact_secrets: false",
    "api_key: null",
    "REDACT_SECRETS=False",
    '"token": "none"',
])
def test_config_literal_under_secret_named_key_is_kept(text):
    assert redact_sensitive_text(text, force=True) == text


def test_opaque_value_under_secret_named_key_still_masked():
    value = "Zq8" + "vN3pL6xR2tY9wB4m"
    out = redact_sensitive_text(f"redact_secrets: {value}", force=True)
    assert value not in out


@pytest.mark.parametrize("text", [
    "python-3.14.7+" + "20260901-linux-x64",
    "torch==2.5.1+" + "20260901.cu124",
    "2.0.0-rc+" + "20260901123045",
])
def test_version_local_segment_is_not_a_phone(text):
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("text", ["call +" + "4915123456789 now", "tel:+" + "4915123456789", "(+" + "15551234567)",
                                  "\u7535\u8bdd+" + "8613812345678", "\u0422\u0435\u043b\u0435\u0444\u043e\u043d+" + "79161234567",
                                  "\u00e9+" + "4915123456789"])
def test_phone_number_still_masked(text):
    assert "****" in redact_sensitive_text(text, force=True)


@pytest.mark.parametrize("text", [
    '    "authorization: bearer ",',
    '    "authorization: bot ",',
    "Authorization: Basic",
    "proxy-authorization: token",
    "Send the `Authorization: Bearer` header.",
    "(Proxy-Authorization: Basic)",
    "Authorization: Token;",
])
def test_bare_authorization_scheme_word_is_kept(text):
    assert redact_sensitive_text(text, force=True) == text


_VALUE = "AbCd1234EfGh5678Zz"


@pytest.mark.parametrize("text", [f"Loaded API_KEY= {_VALUE}", f"API_KEY=\n  {_VALUE}", f"API_KEY= \n{_VALUE}"])
def test_a_value_after_the_equals_sign_is_masked_in_plain_text(text):
    # Only the shell command reading ends the value at a space (#179755); logs and chat text do not.
    assert _VALUE not in redact_sensitive_text(text, force=True)
    assert _VALUE not in redact_for_egress(text)


@pytest.mark.parametrize("text", ['API_KEY=""', "API_KEY=''", 'DB_PASSWORD=""', 'DB_PASSWORD= ""'])
def test_an_empty_quoted_value_is_kept(text):
    assert redact_sensitive_text(text, force=True) == text
    assert redact_for_egress(text) == text


@pytest.mark.parametrize("text", ["API_KEY = s3cr3tvalue", "API_KEY=s3cr3tvalue", "api_key=s3cr3tvalue"])
def test_value_after_the_equals_sign_is_still_masked(text):
    for shown in (redact_sensitive_text(text, force=True), redact_for_egress(text)):
        assert "s3cr3tvalue" not in shown


@pytest.mark.parametrize("header", ["Authorization: Bearer ", "Authorization: Bot ", "Authorization: ", "Authorization: token:"])
def test_authorization_credential_still_masked(header):
    credential = "opaque" + "Cred3ntialValue0123456789"
    out = redact_sensitive_text(f'curl -H "{header}{credential}"', force=True)
    assert credential not in out
    assert out.count('"') == 2


@pytest.mark.parametrize("text", [
    "headers={'Authorization': 'token ' + tok}",
    "headers={'Authorization': 'token %s' % tok}",
    "headers={'Authorization': 'token {}'.format(tok)}",
    "auth = {'Authorization': 'Basic ' + base64.b64encode(b).decode()}",
    'headers={"authorization": "Bearer " + tok}',
    "headers={'Authorization': 'Digest ' + digest_response}",
    "headers={'Authorization': 'Bearer {token}'.format(token=tok)}",
    "headers={'Authorization': 'Bearer {0}'.format(tok)}",
    "headers={'Authorization': 'Bearer %(token)s' % data}",
])
def test_scheme_only_authorization_literal_composition_is_kept(text):
    # Regression for #180445: the literal holds no secret bytes, and masking it corrupts code re-entering prompts.
    assert redact_sensitive_text(text, force=True) == text
    assert redact_derived_text(text) == text


@pytest.mark.parametrize("text,expected", [
    ("headers={'Authorization': 'token abc123def456ghi789'}", "headers={'Authorization': '***'}"),
    ("headers={'Authorization': 'Bearer eyJhbGciOiJIUzI1NiJ9'}", "headers={'Authorization': '***'}"),
    ("headers={'Authorization': 'Basic dGVzdDpzZWNyZXQ='}", "headers={'Authorization': '***'}"),
    ("headers={'Authorization': 'token abc123def456ghi789' + suffix}", "headers={'Authorization': '***' + suffix}"),
    ("headers={'API_KEY': 'token ' + tok}", "headers={'API_KEY': '***' + tok}"),
    ("headers={'Authorization': 'token '}", "headers={'Authorization': '***'}"),
    ("headers={'Authorization': 'Bearer '}", "headers={'Authorization': '***'}"),
])
def test_scheme_prefix_with_credential_or_non_auth_key_still_masked(text, expected):
    assert redact_sensitive_text(text, force=True) == expected
