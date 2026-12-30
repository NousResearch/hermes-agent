"""The A2A audit summary scans only the start of a message."""

import json
import time

import pytest

from plugins.platforms.a2a import security


def _summary(monkeypatch, tmp_path, text):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    security.audit("inbound", "peer-y", "task-1", text)
    return json.loads((tmp_path / "a2a_audit.jsonl").read_text())["summary"]


def test_audit_time_does_not_grow_with_the_message(monkeypatch, tmp_path):
    """The scrub is slow on some repeated text, and a peer may send 1 MB of it."""
    t0 = time.perf_counter()
    summary = _summary(monkeypatch, tmp_path, "password." * 900 + " a=b")
    assert time.perf_counter() - t0 < 5.0
    assert summary == ("password." * 900)[:500]


def test_token_cut_by_the_scan_limit_is_dropped(monkeypatch, tmp_path):
    """A masked key block shrinks, which can pull the end of the scanned part into the summary."""
    key = "PRIVATE " + "KEY"
    block = f"-----BEGIN {key}-----\n" + "MIIEvQIBADANZq8xR2vT9pL4mN7k\n" * 60 + f"-----END {key}-----\n"
    lead = block + "x" * (security._AUDIT_SCAN_CHARS - len(block) - 9) + " "
    summary = _summary(monkeypatch, tmp_path, lead + "gh" + "p_" + "Qq7zP2mX9vLk4nRt8wYb1cDf6gHj3sA05tUv")
    assert summary.startswith("[REDACTED PRIVATE KEY]\nxx") and "gh" + "p_" not in summary


def test_long_word_stays_in_the_summary(monkeypatch, tmp_path):
    text = "decode " + "word-" * 1000
    assert _summary(monkeypatch, tmp_path, text) == text[:500]


_KEY = "PRIVATE " + "KEY"
_BODY = "MIIEvQIBADANZq8xR2vT9pL4mN7k"


@pytest.mark.parametrize("label, extra, eol", [
    (f"PGP {_KEY} BLOCK", "Version: GnuPG v2\n\n", "\n"),
    (f"RSA {_KEY}", "Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,0A1B\n\n", "\n"),
    (_KEY, "", "\\n"),
    (_KEY, "", "\n> "),
    (_KEY, "", " "),
], ids=("pgp", "encrypted_pem", "json_escaped", "quoted_mail", "one_line"))
def test_private_key_cut_by_the_scan_limit_is_masked(monkeypatch, tmp_path, label, extra, eol):
    """The scan ends before the closing line that the whole-block masks need."""
    text = f'use "-----BEGIN {label}-----{eol}{extra}' + (_BODY + eol) * 100 + f'-----END {label}-----" now'
    summary = _summary(monkeypatch, tmp_path, text)
    assert summary.startswith('use "[REDACTED PRIVATE KEY]') and _BODY[:10] not in summary


def test_closed_key_before_a_cut_one_keeps_the_text_between(monkeypatch, tmp_path):
    block = f"-----BEGIN {_KEY}-----\n{_BODY}\n-----END {_KEY}-----\n"
    text = block + "and the second one: " + block.replace(_BODY, "\n".join([_BODY] * 100))
    summary = _summary(monkeypatch, tmp_path, text)
    assert summary == "[REDACTED PRIVATE KEY]\nand the second one: [REDACTED PRIVATE KEY]"


@pytest.mark.parametrize("lead, value", [
    (' {"password": "', "correct horse battery staple"),
    (',"password":"', "correct-horse-battery-staple"),
    (' {"out": "{\\"password\\": \\"', "correct horse battery staple"),
    (" {'password': '", "correct horse battery staple"),
    (" {'password': b'", "correct horse battery staple"),
    (' {"DB_TOKEN": "', "correct horse7Battery2Staple"),
    (",", "gh" + "p_correcthorse7Battery2Staple"),
], ids=("json", "minified", "nested_json", "python_repr", "python_bytes", "short_rest", "unquoted"))
def test_value_cut_by_the_scan_limit_is_dropped(monkeypatch, tmp_path, lead, value):
    """The masked key block pulls the end of the scanned part into the summary."""
    block = f"-----BEGIN {_KEY}-----\n" + (_BODY + "\n") * 55 + f"-----END {_KEY}-----\n"
    pad = "x" * (security._AUDIT_SCAN_CHARS - len(block) - len(lead) - 12)
    summary = _summary(monkeypatch, tmp_path, block + pad + lead + value + '"}' + " tail" * 50)
    assert summary.startswith("[REDACTED PRIVATE KEY]\nxx") and "correct" not in summary


def test_nested_value_in_a_long_string_is_dropped(monkeypatch, tmp_path):
    """The string around it starts in the summary, so it is closed rather than dropped."""
    text = '{"out": "' + f"-----BEGIN {_KEY}-----\\n" + (_BODY + "\\n") * 55 + f"-----END {_KEY}-----\\n"
    text += "x" * (security._AUDIT_SCAN_CHARS - len(text) - 30) + ' \\"password\\": \\"correct horse battery staple\\""}'
    summary = _summary(monkeypatch, tmp_path, text)
    assert summary.startswith('{"out": "[REDACTED PRIVATE KEY]\\nxx') and "correct" not in summary


def test_long_quoted_value_is_masked_by_its_name(monkeypatch, tmp_path):
    """A value that starts in the summary and ends past the scan limit is masked or kept like a whole one."""
    words = "correct horse battery staple " * 100
    assert "horse" not in _summary(monkeypatch, tmp_path, '{"password": "' + words + '"}')
    text = '{"text": "' + words + '"}'
    assert _summary(monkeypatch, tmp_path / "kept", text) == text[:500]


@pytest.mark.parametrize("lead, tail", [
    ("{'token': b'", ""),
    ("{'token': B\"", ""),
    ('{"password": "', " since the '90s"),
    ('{"password": "', " since the '90s\"}"),
], ids=("bytes", "bytes_double", "stray_apostrophe", "stray_apostrophe_in_a_closed_value"))
def test_long_value_is_masked_whatever_it_looks_like(monkeypatch, tmp_path, lead, tail):
    """A bytes prefix, or a stray apostrophe between the summary's end and the scan limit."""
    text = lead + "correct horse battery staple " * 40 + tail + " and so on" * 200
    assert "horse" not in _summary(monkeypatch, tmp_path, text)


def test_long_value_cut_inside_an_escape_is_masked(monkeypatch, tmp_path):
    lead = "{'api_key': b'"
    value = "correcthorse\\n" * 200
    lead = " " * ((security._AUDIT_SCAN_CHARS - len(lead) - 13) % 14) + lead  # the scan ends after a backslash
    text = lead + value + "'}"
    assert text[security._AUDIT_SCAN_CHARS - 1] == "\\"
    assert "horse" not in _summary(monkeypatch, tmp_path, text)
