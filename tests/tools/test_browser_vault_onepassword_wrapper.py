"""A configured op wrapper stays private and origin-bound through the native browser tool."""
import json
from unittest.mock import Mock

import pytest


@pytest.mark.platforms("macos", "linux")
@pytest.mark.parametrize(("failure", "action", "expected"), [
    ("denied", "enter_code", "backend_unavailable"),
    ("timeout", "enter_code", "backend_unavailable"),
    ("invalid", "enter_code", "backend_unavailable"),
    ("empty_field", "enter_code", "backend_unavailable"),
    ("list_denied", "fill", "backend_unavailable"),
    ("list_denied", "enter_code", "backend_unavailable"),
    ("bad_list", "enter_code", "backend_unavailable"),
    ("empty_password", "fill", "backend_unavailable"),
    ("wrong_item", "fill", "backend_unavailable"),
    ("wrong_vault", "fill", "backend_unavailable"),
    ("bad_fields", "fill", "backend_unavailable"),
    ("absent", "enter_code", "code_declined"),
    ("ok", "enter_code", None),
    ("ok", "fill", None),
    ("wrong_origin", "enter_code", "origin_mismatch"),
    ("wrong_origin", "fill", "origin_mismatch"),
])
def test_wrapper_browser_flow(tmp_path, monkeypatch, failure, action, expected):
    from agent.vault_backends import unlock
    from tools import browser_vault_tool as vault

    wrapper = tmp_path / "op-wrapper"
    wrapper.write_text("""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
base = Path(__file__).parent
mode = (base / "mode").read_text()
args = sys.argv[1:]
with (base / "calls").open("a") as f:
    print(json.dumps(args), file=f)
if any(key.startswith(("OP_SESSION", "OP_CONNECT", "OP_SERVICE_ACCOUNT", "OP_ACCOUNT")) for key in os.environ):
    sys.exit(2)
if args == ["item", "list", "--categories", "Login", "--format", "json"]:
    if mode == "list_denied":
        sys.exit("private-fixture-diagnostic")
    if mode == "bad_list":
        print("{"); sys.exit(0)
    print(json.dumps([{"id":"abc", "vault":{"id":"v"}, "urls":[{"href":"https://example.test"}]}]))
elif args[:5] == ["item", "get", "abc", "--vault", "v"]:
    if mode == "timeout" and "--otp" in args:
        import time
        time.sleep(3)
    if mode == "denied":
        sys.exit("private-fixture-diagnostic")
    if "--format=json" in args:
        fields = [] if mode == "absent" else [{"type":"OTP","value":"" if mode == "empty_field" else "test"}]
        print(json.dumps({"id":"other" if mode == "wrong_item" else "abc", "category":"LOGIN",
                          "vault":{"id":"other" if mode == "wrong_vault" else "v"},
                          "fields":None if mode == "bad_fields" else fields}))
    elif "--otp" in args:
        print("invalid" if mode == "invalid" else "123456")
    else:
        print("" if mode == "empty_password" else "fixture-password")
else:
    sys.exit("unknown fixture operation")
""")
    wrapper.chmod(0o700)
    (tmp_path / "mode").write_text(failure)
    monkeypatch.setattr("agent.secret_scope.get_secret", Mock(side_effect=AssertionError("unexpected secret lookup")))
    monkeypatch.setenv("OP_ACCOUNT", "forbidden")
    monkeypatch.setenv("OP_CONNECT_TOKEN", "forbidden")
    monkeypatch.setenv("OP_SESSION_example", "forbidden")
    config = {"onepassword": {"authenticated_wrapper_path": str(wrapper), "binary_path": "/unused"},
              "bitwarden": {"enabled": False}}
    monkeypatch.setattr("agent.vault_backends.base._cfg", lambda: config)
    if failure == "timeout":
        monkeypatch.setattr("agent.vault_backends.onepassword._TIMEOUT", 1.0)
    prompt = Mock(return_value="")
    monkeypatch.setattr(unlock, "can_prompt_here", lambda callback: True)
    monkeypatch.setattr(unlock, "get_code_prompt_callback", lambda: prompt)
    url = "https://other.test" if failure == "wrong_origin" else "https://example.test"
    control = dict(index=0, type="text", name="otp", label="Code", autocomplete="one-time-code")
    if action == "fill":
        control = dict(index=0, type="password", name="password", autocomplete="current-password")
    monkeypatch.setattr(vault, "_focus_bound_origin", lambda *args, **kwargs: None)
    monkeypatch.setattr(vault, "_eval_js", lambda task, js: {
        "success": True, "result": json.dumps([control]) if "querySelectorAll" in js else url,
    })
    def browser_write(task, js):
        return {"success": True, "result": json.dumps(
            {"landed": 1, "reverted": 0, "missing": []} if "reverted" in js else {"filled": 1})}

    write = Mock(side_effect=browser_write)
    monkeypatch.setattr(vault, "_eval_js_secret", write)
    call = vault.browser_vault_fill if action == "fill" else vault.browser_vault_enter_code
    raw = call("op:abc", task_id="fixture")
    result = json.loads(raw)
    assert result.get("error_type") == expected, result
    assert result["success"] is (expected is None)
    assert prompt.call_count == int(failure == "absent")
    assert write.called is (expected is None)
    assert "private-fixture-diagnostic" not in raw
    assert "123456" not in raw
    assert "fixture-password" not in raw
    if failure == "wrong_origin":
        assert all(json.loads(line)[:2] == ["item", "list"] for line in (tmp_path / "calls").read_text().splitlines())
