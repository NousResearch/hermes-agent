"""Script-execution steering hint: the hint must ride the guardian-DENY messages
for the pure inline-interpreter class only, and never when a destructive key co-fires."""
from types import SimpleNamespace
from unittest.mock import patch as mock_patch

import approval.gate as gate


class TestScriptSteerHintHelper:
    def test_pure_script_exec_class_gets_hint(self):
        assert "script file" in gate._script_steer_hint(
            "script execution via heredoc", ["script execution via heredoc"])
        assert "script file" in gate._script_steer_hint(
            "script execution via -e/-c flag", ["script execution via -e/-c flag"])

    def test_non_steer_key_gets_nothing(self):
        assert gate._script_steer_hint("recursive delete", ["recursive delete"]) == ""

    def test_compound_guard_destructive_cofire_suppresses(self):
        # a heredoc co-tagged with a destructive key must not look cheaply fixable
        assert gate._script_steer_hint(
            "script execution via heredoc",
            ["script execution via heredoc", "recursive delete"]) == ""


class TestSmartGateUnattendedDenyMessage:
    SPEC = SimpleNamespace(smart_log="x")

    def _deny(self, monkeypatch, pattern_key):
        monkeypatch.setattr(gate, "_smart_verdict", lambda *a, **k: "deny")
        result, _ = gate._smart_gate(self.SPEC, "cmd", pattern_key, pattern_key,
                                     [pattern_key], "sess-steer-test", human_present=False)
        return result["message"]

    def test_script_exec_deny_carries_hint(self, monkeypatch):
        msg = self._deny(monkeypatch, "script execution via heredoc")
        assert "BLOCKED by smart approval" in msg and "Required fix: write the code to a script file" in msg

    def test_recursive_delete_deny_carries_no_hint(self, monkeypatch):
        msg = self._deny(monkeypatch, "recursive delete")
        assert "Required fix" not in msg


class TestPendingResultSmartDeny:
    SPEC = SimpleNamespace(pending_keys=True, noun="command")

    def _pending(self, pattern_key):
        with mock_patch("approval.notify_lease.stranded_denial", return_value=None):
            return gate._pending_result(self.SPEC, "sess-steer-test", command="cmd",
                                        description=pattern_key, pattern_key=pattern_key,
                                        pattern_keys=[pattern_key], body=None, smart_denied=True)

    def test_smart_deny_pending_text_carries_hint(self):
        assert "Required fix" in self._pending("script execution via -e/-c flag")["message"]

    def test_non_script_smart_deny_pending_text_unchanged(self):
        assert "Required fix" not in self._pending("recursive delete")["message"]
