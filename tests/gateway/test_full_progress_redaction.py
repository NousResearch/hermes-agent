"""Display-only credential masking, independent of global logging policy."""
from copy import deepcopy
import json

import pytest


def redact(value):
    from gateway.full_progress_redaction import _redact_full_progress_args
    return _redact_full_progress_args(value)


@pytest.mark.parametrize("key", ["password", "pass", "pw", "pwd", "passcode", "api_key", "authToken", "database-password", "Authorization", "Cookie", "ssh_key", "recoveryKey"])
def test_recursive_masking_preserves_inputs_and_metadata(monkeypatch, key):
    monkeypatch.setattr("agent.redact._redact_enabled", lambda: False)
    original = {"records": [{key: "cedar731"}, [key, "maple842"]], "monkey": "visible", "token_count": 4}
    before = deepcopy(original)
    safe = redact(original)
    assert safe == {"records": [{key: "***"}, [key, "***"]], "monkey": "visible", "token_count": 4}
    assert original == before


@pytest.mark.parametrize("flag", ["aws-session-token", "auth-token", "database-password", "pass", "pw", "pwd", "passcode"])
@pytest.mark.parametrize("separator", [" ", "="])
def test_cli_flags_preserve_shell_syntax(monkeypatch, flag, separator):
    monkeypatch.setattr("agent.redact._redact_enabled", lambda: False)
    prefix = f"PWD=/workspace/public app --{flag}{separator}"
    suffix = " --token-count 4 --password-file ./public.txt"
    args = {"command": prefix + "'cedar maple'" + suffix}
    assert redact(args) == {"command": prefix + "'***'" + suffix}
    assert "cedar maple" in args["command"]


@pytest.mark.parametrize("option", ["--proxy-header ", "--proxy-header=", "--header ", "-H "])
def test_header_value_and_safe_header(option):
    text = "curl " + option + "'Proxy-Authorization: opaque cedar' -H 'Accept: text/plain'"
    assert redact({"command": text}) == {"command": text.replace("opaque cedar", "***")}


def test_urls_and_registered_values_are_masked_in_nested_copy(monkeypatch):
    monkeypatch.setattr("agent.redact._redact_enabled", lambda: False)
    args = {"url": "https://alice:cedar@example.test/path?code=maple&visible=birch#elm", "note": "ghp_" + "a" * 36}
    before = deepcopy(args)
    safe = redact(args)
    assert safe["url"] == "https://***@example.test/path?code=***&visible=***#***"
    assert args["note"] not in json.dumps(safe)
    assert args == before
