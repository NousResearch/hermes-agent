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


def test_a_secret_field_inside_the_json_value_of_another_field_is_found():
    inner = json.dumps({"password": SECRET})
    text = json.dumps({"output": json.dumps({"token": json.dumps({"n": 1, "u": inner})})})
    assert SECRET not in redact_sensitive_text(text)
