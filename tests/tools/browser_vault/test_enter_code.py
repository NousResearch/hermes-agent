"""User-prompt code fidelity through browser_vault dispatch (regression for #166905)."""

import json
import re

import pytest

from agent import redact
from agent.vault_backends import unlock
from tools import browser_vault_tool
from tools.registry import registry


@pytest.mark.parametrize(
    ("entered", "expected"),
    [
        pytest.param("CASMFA-123456789", "CASMFA-123456789", id="alphanumeric-hyphen"),
        pytest.param(" \tCASMFA-123456789\n", "CASMFA-123456789", id="outer-whitespace"),
        pytest.param("AB-CD-123-XY", "AB-CD-123-XY", id="multiple-hyphens"),
        pytest.param("-ABC123-", "-ABC123-", id="edge-hyphens"),
        pytest.param("AB CD-123", "ABCD-123", id="existing-space-removal"),
        pytest.param("123-456", "123456", id="numeric-hyphen"),
        pytest.param(" 123 - 456 ", "123456", id="numeric-mixed-separators"),
        pytest.param("123456", "123456", id="numeric-unseparated"),
    ],
)
@pytest.mark.parametrize("split_boxes", [False, True], ids=["single-field", "split-fields"])
def test_prompted_code_reaches_the_secret_fill_and_is_redacted(monkeypatch, entered, expected, split_boxes):
    if split_boxes:
        controls = [{"index": i, "type": "tel", "name": f"digit{i}", "autocomplete": "one-time-code",
                     "formIndex": 0, "maxLength": 1} for i in range(len(expected))]
    else:
        controls = [{"index": 0, "type": "password", "name": "token", "autocomplete": "one-time-code"}]
    writes = []
    asked = []

    def evaluate(task_id, expression):
        result = json.dumps(controls) if "querySelectorAll" in expression else "https://acme.test/2fa"
        return {"success": True, "result": result}

    def secret_evaluate(task_id, expression):
        fills = json.loads(re.search(r"const fills = (.*);", expression).group(1))
        writes.extend(fill["value"] for fill in fills)
        return {"success": True, "result": json.dumps({"filled": len(fills)})}

    def prompt(site, hint):
        asked.append((site, hint))
        return entered

    monkeypatch.setattr(browser_vault_tool, "_focus_bound_origin", lambda *a, **k: None)
    monkeypatch.setattr(browser_vault_tool, "_page_backend", lambda *a: None)
    monkeypatch.setattr(browser_vault_tool, "_ensure_supervisor", lambda *a: None)
    monkeypatch.setattr(browser_vault_tool, "_bot_desktop_browser_session", lambda *a: False)
    monkeypatch.setattr(browser_vault_tool, "_eval_js", evaluate)
    monkeypatch.setattr(browser_vault_tool, "_eval_js_secret", secret_evaluate)
    monkeypatch.setattr(unlock, "can_prompt_here", lambda *a: True)
    unlock.set_code_prompt_callback(prompt)
    redact.clear_vault_redaction_values()
    try:
        raw = registry.dispatch("browser_vault", {"action": "enter_code"}, task_id="prompted-code")
        out = json.loads(raw)
        assert out["success"] is True and out["source"] == "user"
        assert out["filled_fields"] == (len(expected) if split_boxes else 1)
        assert asked == [("acme.test", "")]
        assert writes == (list(expected) if split_boxes else [expected])
        assert expected not in raw
        assert redact.redact_sensitive_text(f"page shows {expected}", force=True) == "page shows «redacted-vault-secret»"
    finally:
        unlock.set_code_prompt_callback(None)
        redact.clear_vault_redaction_values()
