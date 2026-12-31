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


@pytest.mark.parametrize("key", ["password", "DB_PASSWORD"])
def test_a_value_cut_off_inside_an_escape_is_still_masked_to_its_quote(key):
    assert redact_sensitive_text(f'{{"{key}": "{SECRET}\\"') == f'{{"{key}": "***"'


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


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("key", ["password", "DB_PASSWORD"])
@pytest.mark.parametrize("end", ['\\"', "\\"])
def test_an_encoded_value_cut_off_inside_an_escape_is_masked(end, key, depth):
    text = f'{{"{key}": "{SECRET}{end}'
    for _ in range(depth):
        text = json.dumps({"output": text, "n": 1})
    out = redact_sensitive_text(text)
    assert SECRET not in out and json.loads(out)["n"] == 1


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("key", ["password", "DB_PASSWORD"])
def test_a_value_that_ends_in_a_raw_backslash_does_not_take_the_next_lines(key, newline):
    field, lines = f'{{"{key}": "C:\\Zqdir\\"}}', newline.join(["", "build ok", "error: 2", 'see "log"'])
    out = redact_sensitive_text(field + lines)
    assert "Zqdir" not in out and out.endswith(lines)
    # The field encoded, the line breaks raw or encoded with it.
    out = redact_sensitive_text(json.dumps(field)[1:-1] + lines.replace('"', '\\"'))
    assert "Zqdir" not in out and out.endswith(lines.replace('"', '\\"'))
    out = redact_sensitive_text(json.dumps({"output": field + lines}))
    assert "Zqdir" not in out and json.loads(out)["output"].endswith(lines)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\\n", "\\r\\n"])
@pytest.mark.parametrize("key", ["password", "api_key", "DB_PASSWORD"])
def test_an_encoded_value_cut_off_before_its_quote_keeps_the_next_lines(key, newline):
    lines = newline.join(["", "build ok", "C:\\tmp\\x failed", 'see \\"log\\"'])
    assert redact_sensitive_text(f'{{\\"{key}\\": \\"{SECRET}{lines}') == f'{{\\"{key}\\": \\"***{lines}'


@pytest.mark.parametrize("key", ["password", "DB_PASSWORD"])
def test_a_value_with_a_line_break_is_masked_whole_in_shell_quotes(key):
    text = json.dumps({key: "pre\nhunt3r", "n": 1}).replace('"', '\\"')
    assert redact_sensitive_text(f'curl -d "{text}"') == f'curl -d "{{\\"{key}\\": \\"***\\", \\"n\\": 1}}"'


def test_an_encoded_value_with_raw_line_breaks_is_masked_to_its_quote():
    assert redact_sensitive_text('\\"password\\": \\"pre\nhunt3r\\" sent') == '\\"password\\": \\"***\\" sent'


def test_a_cut_off_value_in_text_encoded_twice_shows_no_end_of_what_is_behind_it():
    inner = json.dumps('{"password": "hunt3r\nbuild ok: see "log"')[1:-1]
    out = redact_sensitive_text(json.dumps({"output": inner}))
    assert "hunt3r" not in out and redact_sensitive_text(out) == out
