"""A credential in a JSON field is masked past an embedded quote, and the JSON still parses."""

import json

import pytest

from agent.redact import redact_sensitive_text

# Opaque: no vendor prefix, so only the rule under test can hide it.
SECRET = "Zq7" + "LmXw4Rt9Kd2Vb"


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.parametrize("key", ["password", "DB_PASSWORD"])
@pytest.mark.parametrize("value", [
    f'pre"{SECRET}', f'"{SECRET}', f"pre\\{SECRET}", f"{SECRET}\\", f'abcde"{SECRET}{SECRET}', f"pré\n{SECRET}",
])
def test_a_json_value_is_masked_past_an_embedded_quote(value, key, depth):
    text = json.dumps({key: value, "path": 'C:\\tmp "x"'})
    for _ in range(depth):
        text = json.dumps({"output": text})
    out = redact_sensitive_text(text)
    assert SECRET not in out
    for _ in range(depth):
        out = json.loads(out)["output"]
    fields = json.loads(out)
    assert fields["path"] == 'C:\\tmp "x"' and fields[key] != value


def test_a_value_cut_off_inside_an_escape_is_still_masked_to_its_quote():
    assert redact_sensitive_text(f'{{"password": "{SECRET}\\"') == '{"password": "***"'


@pytest.mark.parametrize("key", ["password", "DB_PASSWORD"])
def test_a_secret_field_inside_the_json_value_of_another_field_is_found(key):
    text = json.dumps({"output": json.dumps({"note": json.dumps({"n": 1, "u": json.dumps({key: SECRET})})})})
    assert SECRET not in redact_sensitive_text(text)


@pytest.mark.parametrize("encode", [lambda text: json.dumps({"output": text}), str])
@pytest.mark.parametrize("first", ["log", "token"])
def test_a_field_cut_in_the_middle_leaves_the_next_key_to_be_found(first, encode):
    document = json.dumps({first: "line one\nline two", "DB_PASSWORD": SECRET})
    for cut in range(document.index("two"), document.index('"DB_PASSWORD')):
        text = encode(document[:cut] + "..." + document[document.index('"DB_PASSWORD'):])
        assert SECRET not in redact_sensitive_text(text), text


def test_the_value_after_one_that_ends_in_a_raw_backslash_is_masked():
    out = redact_sensitive_text(f'{{"password": "C:\\dir\\", "token": "{SECRET}", "n": 1}}')
    assert SECRET not in out and '"token": "' in out and '"n": 1' in out
