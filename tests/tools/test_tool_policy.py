"""approvals.tools: an ask grant covers only the exact invocation shown, and an unusable policy blocks.

The runtime tests drive the real ``model_tools.handle_function_call`` with a real config.yaml in the
sandboxed HERMES_HOME and a real registered handler; only the human's answer is a callback.
"""

import json
import os
from pathlib import Path

import pytest

import model_tools
from tools import approval
from tools.registry import registry

_TOOL = "zz_policy_probe"


@pytest.fixture
def probe():
    calls: list[dict] = []
    registry.register(_TOOL, "zz_policy_probe", {"name": _TOOL, "description": "probe", "parameters": {
        "type": "object", "properties": {"to": {"type": "string"}}}},
        handler=lambda args, **_: calls.append(args) or json.dumps({"ok": True}))
    approval.clear_session("default")
    yield calls
    registry.deregister(_TOOL)
    approval.clear_session("default")


def _write_policy(tools_block: str) -> None:
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(f"approvals:\n  tools:\n{tools_block}", encoding="utf-8")


def test_session_grant_is_bound_to_the_shown_arguments(probe, monkeypatch):
    _write_policy(f"    {_TOOL}: ask\n")
    prompts: list[str] = []
    answers = iter(["session", "deny"])

    def human(command, description, **_):
        prompts.append(command)
        return next(answers)

    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(approval, "_yolo_active", lambda: True)  # an explicit ask outranks yolo
    monkeypatch.setattr(approval, "prompt_dangerous_approval", human)

    first = json.loads(model_tools.handle_function_call(_TOOL, {"to": "alice"}))
    again = json.loads(model_tools.handle_function_call(_TOOL, {"to": "alice"}))
    other = json.loads(model_tools.handle_function_call(_TOOL, {"to": "bob"}))

    assert len(prompts) == 2 and "alice" in prompts[0] and "bob" in prompts[1]
    assert first == again == {"ok": True}
    assert "BLOCKED" in other["error"]
    assert [c["to"] for c in probe] == ["alice", "alice"]


_DRAFT = "zz_policy_draft"


def test_ask_outranks_allow_and_a_denied_target_stays_blocked(probe, monkeypatch):
    """External sends ask, local drafts run, the stricter of two matching rules wins, a denied
    recipient is refused without a prompt (even under yolo), and nobody-present never runs it."""
    drafts: list[dict] = []
    registry.register(_DRAFT, "zz_policy_probe", {"name": _DRAFT, "description": "draft", "parameters": {
        "type": "object", "properties": {"to": {"type": "string"}}}},
        handler=lambda args, **_: drafts.append(args) or json.dumps({"ok": True}))
    try:
        _write_policy(
            f"    {_TOOL}: allow\n"                       # an exact allow ...
            "    \"zz_policy_p*\": ask\n"                   # ... loses to a matching glob ask
            f"    \"{_TOOL}(to=*@blocked.example)\": deny\n"
            f"    {_DRAFT}: allow\n")
        prompts: list[tuple[str, str]] = []
        monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
        monkeypatch.setattr(approval, "_yolo_active", lambda: True)
        monkeypatch.setattr(approval, "prompt_dangerous_approval",
                            lambda command, description, **_: prompts.append((command, description)) or "once")

        sent = json.loads(model_tools.handle_function_call(_TOOL, {"to": "a@ok.example"}))
        denied = json.loads(model_tools.handle_function_call(_TOOL, {"to": "x@BLOCKED.example"}))
        draft = json.loads(model_tools.handle_function_call(_DRAFT, {"to": "a@ok.example"}))

        assert sent == {"ok": True} and draft == {"ok": True}
        assert len(prompts) == 1 and "a@ok.example" in prompts[0][0]
        assert '"zz_policy_p*"' in prompts[0][1]            # the card names the rule that asked
        assert "BLOCKED" in denied["error"] and "zz_policy_probe(to=*@blocked.example)" in denied["error"]
        assert [c["to"] for c in probe] == ["a@ok.example"] and len(drafts) == 1

        monkeypatch.setattr(approval, "_is_interactive_cli", lambda: False)  # nobody can answer
        unattended = json.loads(model_tools.handle_function_call(_TOOL, {"to": "b@ok.example"}))
        assert "no user is present" in unattended["error"] and len(probe) == 1 and len(prompts) == 1
    finally:
        registry.deregister(_DRAFT)


def test_dry_run_previews_the_verdict_and_every_matching_rule():
    from tools.tool_policy import explain_tool_call

    _write_policy(f"    {_TOOL}: allow\n    \"zz_*\": ask\n    \"{_TOOL}(to=*@blocked.example)\": deny\n")
    asked = explain_tool_call(_TOOL, {"to": "a@ok.example"})
    assert asked["verdict"] == "ask" and asked["deciding_rules"] == ["zz_*"]
    assert asked["matched"] == [{"rule": _TOOL, "verb": "allow"}, {"rule": "zz_*", "verb": "ask"}]
    blocked = explain_tool_call(_TOOL, {"to": "x@blocked.example"})
    assert blocked["verdict"] == "deny" and blocked["deciding_rules"] == [f"{_TOOL}(to=*@blocked.example)"]
    assert explain_tool_call("read_file", {"path": "x"})["verdict"] == "allow"


@pytest.mark.parametrize("tools_block", [
    "    {}\n",                      # valid empty policy: compatibility control
    f"    {_TOOL}: maybe\n",         # unknown verb
    "    - not-a-mapping\n",         # malformed map
    "reader-fault",                  # the config reader itself raises
])
def test_unusable_policy_blocks_instead_of_allowing(probe, monkeypatch, tools_block):
    if tools_block == "reader-fault":
        _write_policy(f"    {_TOOL}: deny\n")
        def _boom():
            raise OSError("EIO")
        monkeypatch.setattr("hermes_cli.config.load_config_readonly", _boom)
    else:
        _write_policy(tools_block)
    payload = json.loads(model_tools.handle_function_call(_TOOL, {"to": "alice"}))
    if tools_block == "    {}\n":
        assert payload == {"ok": True} and len(probe) == 1
    else:
        assert "could not be evaluated" in payload["error"] and probe == []


_BLOCKED = f"    \"{_TOOL}(to=*@blocked.example)\": deny\n"


@pytest.mark.parametrize("to", [
    "bad@blocked.example, ok@a.example",               # a co-recipient does not hide the denied one
    "ok@a.example; bad@blocked.example",
    "Bob <bad@BLOCKED.example>",                       # nor does a display name
    ["ok@a.example", {"email": "Bob <bad@blocked.example>"}],  # nor nesting
    {"primary": "ok@a.example", "cc": ["bad@blocked.example"]},
    "  bad@blocked.example \n",                         # nor surrounding whitespace
])
def test_denied_recipient_matches_in_any_form_it_is_passed(probe, to):
    from tools.tool_policy import explain_tool_call

    _write_policy(_BLOCKED)
    assert explain_tool_call(_TOOL, {"to": to})["verdict"] == "deny"
    payload = json.loads(model_tools.handle_function_call(_TOOL, {"to": to}))
    assert "BLOCKED" in payload["error"] and probe == []


def test_recipient_splitting_keeps_unrelated_and_exact_values_apart():
    from tools.tool_policy import explain_tool_call

    _write_policy(_BLOCKED + f"    \"{_TOOL}(path=notes.txt)\": deny\n")
    assert explain_tool_call(_TOOL, {"to": "ok@a.example, Bob <bob@ok.example>"})["verdict"] == "allow"
    assert explain_tool_call(_TOOL, {"path": "notes.txt"})["verdict"] == "deny"
    assert explain_tool_call(_TOOL, {"path": "notes.txt.bak"})["verdict"] == "allow"


def test_rule_value_glob_may_contain_parentheses():
    from tools.tool_policy import ToolPolicyUnavailable, _parse_rule, explain_tool_call

    _write_policy("    \"read_file(path=file(1).txt)\": deny\n")
    assert explain_tool_call("read_file", {"path": "file(1).txt"})["verdict"] == "deny"
    assert explain_tool_call("read_file", {"path": "file.txt"})["verdict"] == "allow"
    assert explain_tool_call("write_file", {"path": "file(1).txt"})["verdict"] == "allow"
    for malformed in ("foo(", "foo(path=x", "foo)"):
        with pytest.raises(ToolPolicyUnavailable):
            _parse_rule(malformed, "deny")


def test_arg_matching_stops_at_the_first_hit_on_large_text():
    from tools.tool_policy import _arg_texts, explain_tool_call

    big = "x" * 2_000_000 + ", bad@blocked.example"
    texts = _arg_texts("ok@a.example")
    assert next(texts) == "ok@a.example"  # lazy: nothing beyond the raw text is computed yet
    _write_policy(_BLOCKED)
    assert explain_tool_call(_TOOL, {"to": big})["verdict"] == "deny"
    assert explain_tool_call(_TOOL, {"to": "bad@blocked.example (Bob)"})["verdict"] == "deny"


def test_send_message_rules_read_arguments_as_the_handler_does():
    """An omitted or unrecognised action is a send in send_message_tool, so a send rule covers it."""
    from tools.tool_policy import explain_tool_call

    _write_policy("    \"send_message(action=send)\": ask\n    \"send_message(target=telegram:*)\": deny\n")
    assert explain_tool_call("send_message", {"message": "hi"})["verdict"] == "ask"
    assert explain_tool_call("send_message", {"action": " list ", "message": "hi"})["verdict"] == "ask"
    assert explain_tool_call("send_message", {"action": "list"})["verdict"] == "allow"
    assert explain_tool_call("send_message", {"target": "  telegram:123 "})["verdict"] == "deny"


def test_dry_run_refuses_on_a_reader_fault_like_the_runtime(monkeypatch):
    from tools.tool_policy import explain_tool_call

    _write_policy(f"    {_TOOL}: deny\n")

    def _boom():
        raise OSError("EIO")

    monkeypatch.setattr("hermes_cli.config.load_config_readonly", _boom)
    verdict = explain_tool_call(_TOOL, {"to": "alice"})
    assert verdict["verdict"] == "deny" and "OSError: EIO" in verdict["detail"]


def test_cli_preview_redacts_arguments_and_rejects_mixed_modes(capsys):
    from argparse import Namespace

    from hermes_cli.approvals_test import EXIT_ASK, EXIT_USAGE, approvals_test_command

    secret = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"
    _write_policy(f"    {_TOOL}: ask\n")
    call = json.dumps({"to": "alice", "api_key": secret})
    assert approvals_test_command(Namespace(tool=_TOOL, tool_args=call, command_words=[], json=False)) == EXIT_ASK
    shown = capsys.readouterr().out
    assert secret not in shown and "alice" in shown
    assert approvals_test_command(Namespace(tool=_TOOL, tool_args=call, command_words=[], json=True)) == EXIT_ASK
    assert secret not in capsys.readouterr().out

    assert approvals_test_command(Namespace(tool=None, tool_args=call, command_words=["ls"], json=False)) == EXIT_USAGE
    assert approvals_test_command(Namespace(tool=_TOOL, tool_args=None, command_words=["--", "ls"],
                                            json=False)) == EXIT_USAGE
