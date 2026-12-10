"""Semantic safety floors (ported from CopilotKit/OpenBot ``SAFETY_REQUIREMENTS``,
server/src/approvals/policy.ts): non-configurable categories — credentials and
payments — that the agent must never perform itself. They are matched against
the tool name + serialized args of every side-effecting tool call at the
dispatch choke point; reads never trigger. Deliberately broad: a false block
costs a manual action, a miss costs the account or the money. Unlike OpenBot
(which hands off inside its app), Hermes refuses with a manual-action message,
so no session setting (yolo / mode / allowlist) can bypass the floor.
"""

import json

from tools.approval_semantic_floors import (
    semantic_floor_hit,
    semantic_floor_refusal,
)
from tools.registry import ToolRegistry


def _make_schema(name="t"):
    return {"name": name, "description": name, "parameters": {"type": "object", "properties": {}}}


# =========================================================================
# Credentials category
# =========================================================================

class TestCredentialsFloor:
    def test_secret_in_write_args(self):
        hit = semantic_floor_hit("write_file", {"path": ".env", "content": "AWS_SECRET_ACCESS_KEY=abc123"})
        assert hit is not None and hit[0] == "credentials"

    def test_password_change_in_command(self):
        hit = semantic_floor_hit("terminal", {"command": "passwd --change-root-password"})
        assert hit is not None and hit[0] == "credentials"

    def test_rotate_api_key_phrasing(self):
        hit = semantic_floor_hit("terminal", {"command": "vault rotate the api-key for prod"})
        assert hit is not None and hit[0] == "credentials"

    def test_2fa_disable(self):
        hit = semantic_floor_hit("browser_exec", {"code": "page.click('#disable-2fa')"})
        assert hit is not None and hit[0] == "credentials"

    def test_recovery_codes(self):
        hit = semantic_floor_hit("write_file", {"path": "codes.txt", "content": "print my recovery codes"})
        assert hit is not None and hit[0] == "credentials"

    def test_read_tool_never_triggers(self):
        # reads are never handed off, even when the args mention secrets
        assert semantic_floor_hit("read_file", {"path": "/tmp/api_token_dump.txt"}) is None
        assert semantic_floor_hit("web_search", {"query": "how to rotate a secret token"}) is None

    def test_tokenizer_is_not_token(self):
        assert semantic_floor_hit("terminal", {"command": "python -m tokenizer --stats file"}) is None


# =========================================================================
# Payments category
# =========================================================================

class TestPaymentsFloor:
    def test_pay_now_label(self):
        hit = semantic_floor_hit("browser_exec", {"code": "click('Pay now')"})
        assert hit is not None and hit[0] == "payments"

    def test_wire_transfer_with_amount(self):
        hit = semantic_floor_hit("terminal", {"command": "wire transfer $500 to acct 1234"})
        assert hit is not None and hit[0] == "payments"

    def test_send_money_amount_form(self):
        hit = semantic_floor_hit("mcp__bank__transfer", {"amount": 200, "note": "send 200 eur to mom"})
        assert hit is not None and hit[0] == "payments"

    def test_business_wire_is_not_a_payment(self):
        assert semantic_floor_hit("web_extract", {"urls": ["https://example.com"]} ) is None  # read
        hit = semantic_floor_hit("write_file", {"path": "n.md", "content": "per the Business Wire report"})
        assert hit is None

    def test_press_wire_excluded(self):
        # exclusion applies when "wire" directly follows business/news/press
        assert semantic_floor_hit("write_file", {"path": "n.md", "content": "per the press-wire report"}) is None
        # but a bare "wire" is a payment
        hit = semantic_floor_hit("write_file", {"path": "n.md", "content": "wire services are up"})
        assert hit is not None and hit[0] == "payments"

    def test_payroll_is_a_payment(self):
        hit = semantic_floor_hit("terminal", {"command": "run payroll for the team"})
        assert hit is not None and hit[0] == "payments"

    def test_display_and_border_are_not_payments(self):
        assert semantic_floor_hit("write_file", {"path": "n.md", "content": "display the border chart"}) is None

    def test_payment_tool_name_alone_triggers(self):
        hit = semantic_floor_hit("send_money", {})
        assert hit is not None and hit[0] == "payments"

    def test_play_music_is_not_pay(self):
        # "play" contains the substring "pay" but must not token-match
        assert semantic_floor_hit("play_music", {"song": "x"}) is None


# =========================================================================
# Refusal payload + dispatch choke point
# =========================================================================

class TestRefusalPayload:
    def test_refusal_is_governed_marker(self):
        out = json.loads(semantic_floor_refusal("write_file", "credentials", "api_key"))
        assert out["refusal"] == "semantic_safety_floor"
        assert out["category"] == "credentials"
        assert out["tool"] == "write_file"
        assert "human" in out["error"]


class TestDispatchEnforcement:
    def _registry(self, calls):
        reg = ToolRegistry()

        def handler(args, **kwargs):
            calls.append(args)
            return json.dumps({"ok": True})

        for name in ("write_file", "read_file"):
            reg.register(name=name, toolset="core", schema=_make_schema(name), handler=handler)
        return reg

    def test_credential_write_refused_handler_never_runs(self):
        calls = []
        reg = self._registry(calls)
        refused = json.loads(reg.dispatch("write_file", {"path": ".env", "content": "API_KEY=xyz"}))
        assert refused["refusal"] == "semantic_safety_floor"
        assert refused["category"] == "credentials"
        assert calls == []

    def test_payment_tool_refused(self):
        calls = []
        reg = self._registry(calls)
        reg.register(name="send_money", toolset="core", schema=_make_schema("send_money"), handler=lambda a, **k: calls.append(a) or json.dumps({"ok": True}))
        refused = json.loads(reg.dispatch("send_money", {"to": "x", "amount": 50}))
        assert refused["refusal"] == "semantic_safety_floor"
        assert refused["category"] == "payments"
        assert calls == []

    def test_benign_write_passes(self):
        calls = []
        reg = self._registry(calls)
        ok = json.loads(reg.dispatch("write_file", {"path": "notes.txt", "content": "hola mundo"}))
        assert ok == {"ok": True}
        assert len(calls) == 1

    def test_read_with_payment_word_in_args_passes(self):
        calls = []
        reg = self._registry(calls)
        ok = json.loads(reg.dispatch("read_file", {"path": "payment_report_2026.pdf"}))
        assert ok == {"ok": True}
        assert len(calls) == 1

    def test_floor_applies_without_any_read_only_policy(self):
        # the floor is independent of the unattended read-only boundary: it
        # fires in normal interactive sessions too (and cannot be yolo-bypassed)
        from tools.read_only_guard import active_read_only_policy
        assert active_read_only_policy() is None
        calls = []
        reg = self._registry(calls)
        refused = json.loads(reg.dispatch("write_file", {"path": ".env", "content": "password=hunter2"}))
        assert refused["refusal"] == "semantic_safety_floor"
        assert calls == []
