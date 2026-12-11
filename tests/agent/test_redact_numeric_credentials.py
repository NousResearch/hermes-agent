"""A credential typed as a number (YAML loads ``api_key: 918273645546372819`` as int) is masked."""
from __future__ import annotations

import json
import re
import time

from agent.redact import (
    clear_vault_redaction_values,
    redact_sensitive_text,
    redact_terminal_output,
    register_vault_redaction_value,
)
from agent.redact_structured import redact_structured

SECRET = 918273645546372819


def test_structured_masks_numeric_credentials_and_keeps_other_numbers():
    # The corrupting sibling forces the hard pass, which keeps numbers too.
    for extra in ({}, {"cmd": "psql; export DB_PASSWORD=pw1longervalue99"}):
        payload = {"api_key": SECRET, "provider": {"password": 123456, "client_secret": 3.14159},
                   "max_tokens": 4096, "port": 8080, "ratio": 0.5, "token": True, **extra}
        out = redact_structured(payload)
        assert str(SECRET) not in json.dumps(out) and "123456" not in json.dumps(out)
        assert "3.14159" not in json.dumps(out)
        assert (out["max_tokens"], out["port"], out["ratio"], out["token"]) == (4096, 8080, 0.5, True)


def test_structured_masks_numeric_credentials_inside_lists_under_a_secret_key():
    out = redact_structured({"api_keys": [SECRET, [SECRET, {"port": 8080}]], "password": (SECRET,),
                             "ports": [8080, 443], "stop_tokens": [50256, 2]})
    assert out == {"api_keys": ["***", ["***", {"port": 8080}]], "password": ("***",),
                   "ports": [8080, 443], "stop_tokens": [50256, 2]}


def test_structured_masks_number_equal_to_registered_secret_and_keeps_siblings():
    register_vault_redaction_value("123456")
    try:
        assert redact_structured({"value": 123456, "port": 8080}) == {"value": "***", "port": 8080}
    finally:
        clear_vault_redaction_values()


def test_text_masks_bare_numeric_credential_fields_in_json_and_repr():
    fields = {"api_key": SECRET, "DB_PASSWORD": 123456, "max_tokens": 4096, "token_count": 7}
    for text in (json.dumps(fields), json.dumps({"output": json.dumps(fields)}), str(fields)):
        out = redact_sensitive_text(text, force=True)
        assert str(SECRET) not in out and "123456" not in out, out
        assert re.search(r"max_tokens\\*[\"']: 4096\b", out) and re.search(r"token_count\\*[\"']: 7\b", out), out
    assert json.loads(redact_sensitive_text(json.dumps(fields), force=True))["max_tokens"] == 4096


def test_key_with_literal_backslash_before_escaped_quote_is_masked():
    # Opening escape run longer than the closing one: a literal backslash, then the escaped key quote.
    for text in (f'\\\\\\"api_key\\": {SECRET}', f'x\\\\"api_key\\": {SECRET}', f'{{\\"api_key\\": {SECRET}}}'):
        out = redact_sensitive_text(text, force=True)
        assert str(SECRET) not in out and out.endswith(('\\"***\\"', '\\"***\\"}')), out


def test_long_backslash_run_redacts_in_linear_time():
    # Untrusted tool output: a match starting inside a backslash run rescanned the run (quadratic).
    start = time.perf_counter()
    redact_sensitive_text("\\" * 1_000_000 + ":", force=True)
    assert time.perf_counter() - start < 2.0


def test_terminal_diagnostic_lines_mask_numeric_credentials_but_source_lines_stay():
    for line in ("RuntimeError: {'api_key': 918273645546372819}", 'E       assert {"api_key": 918273645546372819} == {}'):
        assert str(SECRET) not in redact_terminal_output(line, "python app.py", force=True)
    kept = "ValueError: {'max_tokens': 4096, 'port': 8080}\nconfig = {'api_key': 918273645546372819}"
    assert redact_terminal_output(kept, "python app.py", force=True) == kept


def test_structured_masks_int_too_long_for_text_without_raising():
    out = redact_structured({"api_key": 10**5000, "count": 10**5000, "port": 8080})
    assert out == {"api_key": "***", "count": "***", "port": 8080}
