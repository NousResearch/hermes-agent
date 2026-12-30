"""A credential behind an auth scheme word, and the ``authorization`` / ``private_key`` fields of a form body."""

import pytest

from agent.redact import redact_sensitive_text

# Opaque: no vendor prefix, so only the rule under test can hide it.
SECRET = "Zq7" + "LmXw4Rt9Kd2Vb"


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("text", [
    f"authorization=Bearer {SECRET}",
    f"authorization=Bearer {SECRET}&foo=bar",
    f"AUTHORIZATION=Bearer {SECRET}",
    f'authorization="Bearer {SECRET}"',
    f"HTTP_AUTHORIZATION='Basic {SECRET}'",
    f"see authorization = Token {SECRET} in the log",
    "authorization=Basic " + "dXNlcjpw" + "YXNz",
    f"authorization=Bot 8172635495:{SECRET}AbCdEfGhIjKlMnOp",
    f"see token=Bot 8172635495:{SECRET}AbCdEfGhIjKlMnOp here",
    f"API_TOKEN=Bearer {SECRET}",
    f'api_token="Bearer {SECRET}"',
])
def test_the_credential_after_a_scheme_word_is_masked(text):
    out = redact_sensitive_text(text)
    assert SECRET not in out and "dXNlcjpw" not in out
    assert out.count('"') == text.count('"') and out.count("'") == text.count("'")
    assert ("&foo=bar" in out) == ("&foo=bar" in text)


def test_an_authorization_assignment_keeps_its_scheme_word():
    assert redact_sensitive_text("authorization=Bearer hunt3r") == "authorization=Bearer ***"


@pytest.mark.parametrize("text", [
    "authorization=Bearer ${API_KEY}",
    "authorization=Bearer TOKEN",
    "authorization = `Bearer {token}`",
    "authorization=Bearer YOUR_API_KEY_1",
    "authorization=Bearer your-token-here",
    'Authorization = "Bearer ..."',
    "the authorization = basic or digest",
    "authorization = basic authentication",
    "authorization = Basic Authentication",
    "authorization=Bearer accessToken",
    "auth = basic myAccessTokenName",
    "auth = OAuth 2.0 flow",
    "token = token + char",
    "const isAuth = token === expected;",
    "agent._current_turn_token = token = mint_uid()",
    "String auth = token instanceof BearerToken ? a : b;",
    "auth: retries=basic Zq7LmXw4Rt9Kd2Vb",
])
def test_references_words_and_other_keys_are_kept(text):
    assert redact_sensitive_text(text) == text


@pytest.mark.parametrize("key", ["authorization", "Authorization", "private_key"])
def test_form_bodies_mask_authorization_and_private_key(key):
    # code_file: the form pass alone, without the assignment passes.
    out = redact_sensitive_text(f"action=sign&{key}={SECRET}&scope=read", code_file=True)
    assert out == f"action=sign&{key}=***&scope=read"
