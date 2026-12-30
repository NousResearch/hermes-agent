"""Regression tests for plugin pre_tool_call approval rule_key fallback (#174462)."""

from hermes_cli.plugins import resolve_pre_tool_block
from tools.terminal_tool import set_approval_callback


def test_approve_without_rule_key_keeps_distinct_reasons_separate(monkeypatch, tmp_path):
    """Missing rule_key must fall through to the reason-hash fallback in
    request_tool_approval so one rule's session/always approval does not
    blanket unrelated rules on the same tool."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    prompts = []

    def _answer(command, description, **kwargs):
        prompts.append(description)
        return "session" if len(prompts) == 1 else "deny"

    def _hook(hook_name, **kwargs):
        if hook_name != "pre_tool_call":
            return []
        if ".github" in kwargs["args"]["path"]:
            return [{"action": "approve", "message": "rule B: changes the deployment pipeline"}]
        return [{"action": "approve", "message": "rule A: writes outside the workspace"}]

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook)
    set_approval_callback(_answer)
    try:
        assert resolve_pre_tool_block("write_file", {"path": "../notes.txt"}) is None
        blocked = resolve_pre_tool_block("write_file", {"path": ".github/workflows/deploy.yml"})
        assert blocked is not None
        assert len(prompts) == 2
        assert "rule A" in prompts[0]
        assert "rule B" in prompts[1]
    finally:
        set_approval_callback(None)
