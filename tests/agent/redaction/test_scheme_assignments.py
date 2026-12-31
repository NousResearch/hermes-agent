"""A credential behind an auth scheme word, and the ``authorization`` / ``private_key`` fields of a form body."""

import json

import pytest

from agent.redact import redact_code_output, redact_sensitive_text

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
    "authorization=Basic " + "dXNlcjpw" + "YXNz_aBcD",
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


@pytest.mark.parametrize("lead", ["-", "_", "~", "."])
@pytest.mark.parametrize("key", ["authorization", "API_TOKEN", "api_token"])
@pytest.mark.parametrize("quote", ["", '"', "'"])
def test_a_credential_may_start_with_any_bearer_token_character(quote, key, lead):
    out = redact_sensitive_text(f"{key}={quote}Bearer {lead}{SECRET}{quote}")
    assert SECRET not in out and out.count(quote or "=") == (2 if quote else 1)


@pytest.mark.parametrize("text, masked", [
    ("authorization=Bearer abc123,user=bob;path=/x", "authorization=Bearer ***,user=bob;path=/x"),
    ("API_TOKEN=Bearer abc123,user=bob;path=/x", "API_TOKEN=***,user=bob;path=/x"),
    ("authorization=Bearer hunt3r|public=keep", "authorization=Bearer ***|public=keep"),
    ('authorization=Bearer hunt3r,user="bob"', 'authorization=Bearer ***,user="bob"'),
    ("authorization=Bearer hunt3r; echo ok", "authorization=Bearer ***; echo ok"),
    ("authorization=Bearer TOKEN,retries=3", "authorization=Bearer TOKEN,retries=3"),
    # Part of the credential, or text that cannot be told from it: no head and tail around a short one.
    (f"authorization=Bearer 12|{SECRET}", "authorization=Bearer ***"),
    (f'authorization="Bearer 12|{SECRET}="', 'authorization="Bearer ***"'),
    ("authorization=Bearer hunt3r,and-some-more-text", "authorization=Bearer ***"),
])
def test_the_fields_after_a_credential_are_kept(text, masked):
    assert redact_sensitive_text(text) == masked


@pytest.mark.parametrize("separator", [",", "&", "|", '"', "'"])
def test_a_value_that_only_starts_like_a_mask_is_masked(separator):
    assert SECRET not in redact_sensitive_text(f"API_TOKEN=***{separator}{SECRET}")


@pytest.mark.parametrize("first", ["Bearer abc123", "***"])
@pytest.mark.parametrize("key", ["DB_PASSWORD", "db_password", "db.password"])
@pytest.mark.parametrize("separator", ["\\n", ",", ";", '","'])
def test_the_assignment_behind_a_masked_one_is_masked(separator, key, first):
    out = redact_sensitive_text(f'{{"cmd":["API_TOKEN={first}{separator}{key}={SECRET}"]}}')
    assert SECRET not in out and f"API_TOKEN=***{separator}{key}=" in out


@pytest.mark.parametrize("separator", ["\\n", "\\r\\n", "\\t", "\\u0026", ",", ";", "|", "&"])
@pytest.mark.parametrize("key", ["password", "Password", "PassWord", "Token", "api_key", "apiKey", "authorization"])
@pytest.mark.parametrize("first", ["API_TOKEN", "api_token", "db.token", "password"])
def test_a_secret_field_joined_to_a_mask_is_masked_whole(first, key, separator):
    fields = f"{first}=***{separator}{key}=%s{separator}user=bob"
    for text in (fields, f'{{"output":"{fields}","n":1}}', f"{fields} ok"):
        out = redact_sensitive_text(text % "hunt3r")
        assert out == text % "***" and redact_sensitive_text(out) == out
        assert "hunt3r" not in redact_sensitive_text(text % "hunt3r", file_read=True, secret_file=True)


@pytest.mark.parametrize("text, masked", [
    ("API_TOKEN=***,Password=hun,t3r&x", "API_TOKEN=***,Password=***"),
    ("api_token=***,password=hu,(n;}t'(3r|=", "api_token=***,password=***"),
    (f'api_token=***|password="12|{SECRET}="|n=1', 'api_token=***|password="***"|n=1'),
    ("api_token=***,password=\":hunt3r\"", "api_token=***,password=\"***\""),
    ("api_token=***,apiKey=12345678901234567890", "api_token=***,apiKey=***"),
    ("api_token=***;pwd=hunt3r;Passphrase=hunt3r", "api_token=***;pwd=***;Passphrase=***"),
    ("api_token=***,password=4096;password2=4096", "api_token=***,password=***;password2=***"),
    ("api_token=***,secret_id=hunt3r;secretId=hunt3r;key_id=k1", "api_token=***,secret_id=***;secretId=***;key_id=k1"),
    ("API_TOKEN=***,Password=hun\\t3r", "API_TOKEN=***,Password=***"),
    ("API_TOKEN=***,Password='hunt3r'", "API_TOKEN=***,Password='***'"),
    ('{"o":"API_TOKEN=\\"***\\"\\nPassword=\\"hunt3r\\""}', '{"o":"API_TOKEN=\\"***\\"\\nPassword=\\"***\\""}'),
    ("API_TOKEN=«redacted:ghp_…»,Password=hunt3r", "API_TOKEN=«redacted:ghp_…»,Password=***"),
    # The first value is masked by the assignment passes themselves.
    (f'api_token="{SECRET}";apiKey=hunt3r', 'api_token="***";apiKey=***'),
    # An empty value at the end of a string.
    ('{"o":"api_token=***\\npassword="}', '{"o":"api_token=***\\npassword="}'),
    ('{"o":"API_TOKEN=\\"***\\",Password=\\"\\""}', '{"o":"API_TOKEN=\\"***\\",Password=\\"\\""}'),
    # Parameters of a web address stay, and so do fields that are not secret.
    ("https://x.test/?token=***&key=abc", "https://x.test/?token=***&key=abc"),
    ("user=***,key=abc", "user=***,key=abc"),
    ("API_TOKEN=***,MAX_TOKENS=4096", "API_TOKEN=***,MAX_TOKENS=4096"),
    ("API_TOKEN=***,SORT_KEY=name", "API_TOKEN=***,SORT_KEY=name"),
    ("api_token=***,max_tokens=4096;author=bob", "api_token=***,max_tokens=4096;author=bob"),
    ("api_token=***,use_token=false|keyboard=us", "api_token=***,use_token=false|keyboard=us"),
    ("api_token=***,token_type=bearer;bypass=x", "api_token=***,token_type=bearer;bypass=x"),
    ("api_token=***,api_key=${API_KEY}", "api_token=***,api_key=${API_KEY}"),
])
def test_what_is_joined_to_a_mask_ends_where_the_field_ends(text, masked):
    assert redact_sensitive_text(text) == masked


@pytest.mark.parametrize("line, masked", [
    ("FOO=API_TOKEN=***,Password=hunt3r", "FOO=API_TOKEN=***,Password=***"),
    ("API_TOKEN=***,DB_PASSWORD=hunt3r-long-value", "API_TOKEN=***"),
    ("API_TOKEN=***\\npassword=hunt3r", "API_TOKEN=***"),
])
def test_code_output_shows_no_end_of_a_value_joined_to_a_mask(line, masked):
    assert redact_code_output(line) == masked


@pytest.mark.parametrize("separators", [None, (",", ":")])
@pytest.mark.parametrize("quote", ["", '"', "'"])
@pytest.mark.parametrize("key", ["API_TOKEN", "api_token", "db.token", "authorization"])
@pytest.mark.parametrize("after", ["", "}", ",user=bob"])
def test_json_around_a_masked_assignment_still_parses(after, key, quote, separators):
    text = json.dumps({"cmd": f"{key}={quote}Bearer {SECRET}{quote}{after}", "other": "keep"}, separators=separators)
    for options in ({}, {"file_read": True, "secret_file": True}):
        out = redact_sensitive_text(text, **options)
        assert SECRET not in out and json.loads(out)["other"] == "keep"
        assert redact_sensitive_text(out, **options) == out


def test_json_with_several_masked_assignments_still_parses():
    text = json.dumps({"output": f"api_token=Bearer {SECRET}\ndb_token=Bearer {SECRET}\n", "code": 0})
    out = redact_sensitive_text(text)
    assert json.loads(out) == {"output": "api_token=***\ndb_token=***\n", "code": 0}
    assert redact_sensitive_text(out) == out


def test_an_authorization_assignment_keeps_its_scheme_word():
    assert redact_sensitive_text("authorization=Bearer hunt3r") == "authorization=Bearer ***"


@pytest.mark.parametrize("text", [
    "authorization=Bearer ${API_KEY}",
    "authorization=Bearer TOKEN",
    "authorization = `Bearer {token}`",
    "authorization=Bearer YOUR_API_KEY_1",
    "authorization=Bearer _YOUR_API_KEY_1",
    "authorization=Bearer your-token-here",
    'Authorization = "Bearer ..."',
    "the authorization = basic or digest",
    "authorization = basic authentication",
    "authorization = Basic Authentication",
    "authorization=Bearer accessToken",
    "authorization = token client.getApiKey()",
    "authorization=\nBot worker-42 stopped",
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
