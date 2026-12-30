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


@pytest.mark.parametrize("name", ["x-api-key", "X-Auth-Token", "Authorization", "Proxy-Authorization", "Cookie", "set-cookie"])
@pytest.mark.parametrize("value", [VALUE, f"Basic {VALUE}", f"{VALUE} Field", f"session={VALUE}; a=b", f"a\\'{VALUE}"])
@pytest.mark.parametrize("form", [
    "{{'accept': '*/*', '{n}': '{v}', 'host': 'service.example'}}",
    "{{b'accept': b'*/*', b'{n}': b'{v}', b'host': b'service.example'}}",
    "[(b'accept', b'*/*'), (b'{n}', b'{v}'), (b'host', b'service.example')]",
    "[('{n}', '{v}'), ('host', 'service.example')]",
    "bad header ('{n}', '{v}') for service.example",
    "[('accept', '*/*'), ('{n}', '{v}'), ('host', 'service.example')]",
    '{{"accept": "*/*", "{n}": "{v}", "host": "service.example"}}',
])
def test_a_printed_header(form, name, value):
    shown = mask_exception_text("request failed: " + form.format(n=name, v=value))
    assert VALUE not in shown
    assert name in shown
    assert "service.example" in shown


@pytest.mark.parametrize("secret", ["Bearer hunter", "basic dXNlcjpwYXNz", "dXNlcjpwYXNz", "correct-horse", "abcdefghijklmnopqrst"])
def test_a_credential_of_letters_only(secret):
    assert secret.split()[-1] not in mask_exception_text(f"[(b'x-api-key', b'{secret}')]")


@pytest.mark.parametrize("text", [f"{{'x-api-key': '{VALUE}", f"[(b'Cookie', b'session={VALUE}\nnext line"])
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
    "unknown header 'cookie', expected 'accept'",
    "{'x-api-key': '${SERVICE_API_KEY}'}",
    "404 for url: https://service.example/request?page=2",
    "KeyError: 'authorization'",
])
def test_text_without_a_credential_stays(text):
    assert mask_exception_text(text) == text
