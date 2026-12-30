"""A stored tool result is JSON text: each of its strings is redacted as the text it stands for (#159006)."""

import json

import pytest

from gateway.session_results import _redacted

# Opaque: no vendor prefix, so only the name in front of a value can hide it.
SECRETS = [f"Zq{i}" + "LmXw4Rt9Kd2VbNh" for i in range(4)]
NAMES = ["A_TOKEN", "B_PASSWORD", "C_SECRET", "D_API_KEY"]


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("line, lower", [
    ('{} = "{}"', False), ('{} = "{}"', True), ("{} = {}", False), ("{} = {}", True), ("{}={}", False), ('{}="{}"', False),
    ("{}: {}", True), ('{}: "{}"', True),
])
@pytest.mark.parametrize("depth", [1, 2])
def test_every_line_is_masked_and_every_name_is_kept(line, lower, depth):
    names = [n.lower() for n in NAMES] if lower else NAMES
    text = "\n".join(line.format(*pair) for pair in zip(names, SECRETS))
    for _ in range(depth):
        text = json.dumps({"content": text, "total_lines": 4})
    out = _redacted(text)
    assert not [s for s in SECRETS if s in out]
    for _ in range(depth):
        document = json.loads(out)
        assert document["total_lines"] == 4
        out = document["content"]
    assert [row.split("=")[0].split(":")[0].strip() for row in out.splitlines()] == names


@pytest.mark.parametrize("value", [SECRETS[0], f"{SECRETS[0]}\nA_TOKEN={SECRETS[1]}\n{SECRETS[2]}", f'a"{SECRETS[0]}'])
def test_a_secret_key_masks_its_whole_value(value):
    out = _redacted(json.dumps({"api_key": value, "note": "kept"}))
    assert not [s for s in SECRETS if s in out]
    assert json.loads(out)["note"] == "kept"


def test_a_numeric_value_of_a_secret_key_is_masked():
    assert json.loads(_redacted('{"password": 918273645546, "line": 918273645546}')) == {"password": "***", "line": 918273645546}


@pytest.mark.parametrize("content", [
    f"cmd = ['docker', 'login',\n       '-p', '{SECRETS[0]}']", f"p.add('--password', '{SECRETS[0]}\tx')", f"['--token', '{SECRETS[0]}']",
])
def test_a_python_list_inside_a_string_leaves_the_document_valid(content):
    out = json.loads(_redacted(json.dumps({"content": content, "n": 1})))
    assert SECRETS[0] not in out["content"] and out["n"] == 1
    assert out["content"].count("'") == content.count("'")


@pytest.mark.parametrize("line", ["    '--token',", "'docker', 'login', '-p',"])
def test_the_boundary_between_two_strings_is_no_list_item(line):
    from agent.redact import redact_sensitive_text

    text = json.dumps({"lines": ["cmd = [", line, "    value,", "]"]}, separators=(",", ":"))
    assert _redacted(text) == text
    json.loads(redact_sensitive_text(text))


def test_a_list_item_masked_inside_an_escape_pair_leaves_the_document_valid():
    value = 'ab"cd' + SECRETS[0] + '\\"x\\'
    out = json.loads(_redacted(json.dumps({"argv": ["--token", value, "--x"]})))
    assert len(out["argv"]) == 3 and SECRETS[0] not in out["argv"][1]


@pytest.mark.parametrize("indent", [None, 2])
def test_a_registered_value_is_found_before_the_document_is_taken_apart(monkeypatch, indent):
    registered = json.dumps({"user": "svc", "pin": SECRETS[0]}, indent=indent)
    monkeypatch.setattr("agent.redact.redact_secret_source_values", lambda text: text.replace(registered, "[SOURCE]").replace("4711", "0"))
    assert SECRETS[0] not in _redacted(registered)
    assert json.loads(_redacted(json.dumps({"output": registered, "line": 4711}))) == {"output": "[SOURCE]", "line": 0}


def test_an_option_and_its_value_in_a_list_stay_a_valid_list():
    argv = json.loads(_redacted(json.dumps({"argv": ["run", "--token", SECRETS[0], "--port", "80"]})))["argv"]
    assert argv[:2] + argv[3:] == ["run", "--token", "--port", "80"] and SECRETS[0] not in argv[2]


def test_a_key_block_with_one_item_per_line_is_masked():
    block = ["-----BEGIN RSA " + "PRIVATE KEY-----", "MIIEow" + SECRETS[0] * 3, "-----END RSA " + "PRIVATE KEY-----"]
    assert json.loads(_redacted(json.dumps({"lines": block, "n": 1})))["n"] == 1
    block[0] = 'PRIVATE_KEY="' + block[0]
    for document in ({"lines": block}, {"head": block[:2], "tail": block[2:]}):
        assert SECRETS[0] not in _redacted(json.dumps(document))


@pytest.mark.parametrize("ascii_only", [True, False])
def test_a_changed_string_is_written_as_the_document_was(ascii_only):
    out = _redacted(json.dumps({"content": f"é A_TOKEN={SECRETS[0]}"}, ensure_ascii=ascii_only))
    assert SECRETS[0] not in out and out.isascii() is ascii_only


@pytest.mark.parametrize("text", [
    '{ "a":1.50, "a": 1e5,\t"p": "C:\\/x\\u00e9", "n": [null, true] }',
    json.dumps({"content": "def f(token): return token\nprint(1)"}, indent=2),
    "[]", '{"a": " x=1&b=2 "}',
])
def test_a_document_without_a_secret_keeps_its_bytes(text):
    assert _redacted(text) == text


@pytest.mark.parametrize("text", [f"A_TOKEN={SECRETS[0]}\nB=1", f'{{"content": "A_TOKEN={SECRETS[0]} ', "[" * 100_000])
def test_other_text_is_redacted_as_text(text):
    from agent.redact import redact_sensitive_text

    assert _redacted(text) == redact_sensitive_text(text)


def test_the_setting_that_turns_redaction_off_is_followed(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    text = json.dumps({"password": 918273645546, "content": f"A_TOKEN={SECRETS[0]}", "argv": ["--token", SECRETS[1]]})
    assert _redacted(text) == text
