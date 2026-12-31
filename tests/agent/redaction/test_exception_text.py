"""``mask_exception_text``: request URLs and headers an exception quotes, however Python printed them."""

import pytest

from agent.redaction.exception_text import mask_exception_text

VALUE = "opaquevalue12345"


@pytest.mark.parametrize("text", [
    f"404 for url: https://service.example/request?api_key={VALUE}&page=2",
    f"404 for url: /request?page=2&token={VALUE}",
    f"cannot connect to https://{VALUE}:x@service.example/request",
])
def test_a_request_url(text):
    shown = mask_exception_text(text)
    assert VALUE not in shown
    assert "/request" in shown


@pytest.mark.parametrize("name", [
    "x-api-key", "X-Auth-Token", "Authorization", "Proxy-Authorization", "Cookie", "set-cookie",
    "X-Subscription-Token", "xi-api-key", "X-Browser-Use-API-Key", "x-amz-security-token", "x-anonymous-api-secret"])
@pytest.mark.parametrize("value", [VALUE, f"Basic {VALUE}", f"{VALUE} Field", f"session={VALUE}; a=b", f"a\\'{VALUE}"])
@pytest.mark.parametrize("form", [
    "{{'accept': '*/*', '{n}': '{v}', 'host': 'service.example'}}",
    "{{b'accept': b'*/*', b'{n}': b'{v}', b'host': b'service.example'}}",
    "[(b'accept', b'*/*'), (b'{n}', b'{v}'), (b'host', b'service.example')]",
    "[('{n}', '{v}'), ('host', 'service.example')]",
    "bad header ('{n}', '{v}') for service.example",
    "[('accept', '*/*'), ('{n}', '{v}'), ('host', 'service.example')]",
    '{{"accept": "*/*", "{n}": "{v}", "host": "service.example"}}',
    "{{'accept': ['*/*'], '{n}': ['{v}'], 'host': ['service.example']}}",
    "{{'{n}': ('{v}', '{v}'), 'host': 'service.example'}}",
    "{{'{n}': {{b'a=b', b'{v}'}}, 'host': 'service.example'}}",
    "[('{n}', ['{v}']), ('host', ['service.example'])]",
    '{{\n  "{n}": [\n    "a=b",\n    "{v}"\n  ],\n  "host": "service.example"\n}}',
])
def test_a_printed_header(form, name, value):
    shown = mask_exception_text("request failed: " + form.format(n=name, v=value))
    assert VALUE not in shown
    assert name in shown
    assert "service.example" in shown


@pytest.mark.parametrize("secret", ["Bearer hunter", "basic dXNlcjpwYXNz", "dXNlcjpwYXNz", "correct-horse", "abcdefghijklmnopqrst",
                                    "abcdefghijklmno", "hunter", "Key abcdefghijklmno", "Splunk abcdefghijklmno",
                                    "SSWS abcdefghijklmno", "Vapid abcdefghijklmno", "Token invalid"])
def test_a_credential_of_letters_only(secret):
    assert secret.split()[-1] not in mask_exception_text(f"[(b'x-api-key', b'{secret}')]")


@pytest.mark.parametrize("text", [f"{{'x-api-key': '{VALUE}", f"[(b'Cookie', b'session={VALUE}\nnext line",
                                  f"{{'x-api-key': ['a=b', '{VALUE}"])
def test_a_printed_header_that_was_cut_off(text):
    shown = mask_exception_text(text)
    assert VALUE not in shown
    assert shown.endswith("next line") == text.endswith("next line")


@pytest.mark.parametrize("text", [
    "auth type must be one of ('apikey', 'oauth2')",
    "expected one of ('password', 'oauth'), ('apikey', 'oauth')",
    "invalid columns: [('cookie', 'string'), ('host', 'string')]",
    "missing fields: {'x-api-key': 'Field required', 'Cookie': 'This field is required!'}",
    "auth type must be one of ['apikey', 'oauth']",
    "missing fields: {'x-api-key': ['Field required'], 'Cookie': ('Input should be a valid string', 'missing')}",
    "bad fields: {'Cookie': 'Too long', 'x-api-key': 'Too many requests', 'x-auth-token': 'has expired'}",
    "bad fields: {'Cookie': 'Expected string', 'x-api-key': 'Cannot parse', 'x-auth-token': 'Exceeds size limit'}",
    "bad schema: {'x-api-key': {'type': 'opaque', 'in': 'header'}}",
    "bad schema: {'Authorization': []}",
    "expected ('authorization', 'bearer')",
    "unknown header 'cookie', expected 'accept'",
    "{'x-api-key': '${SERVICE_API_KEY}'}",
    "404 for url: https://service.example/request?page=2",
    "KeyError: 'authorization'",
])
def test_text_without_a_credential_stays(text):
    assert mask_exception_text(text) == text
