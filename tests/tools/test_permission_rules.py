"""Tests for the declarative permission rules (permissions.allow/ask/deny)."""
import json

import pytest

from tools.permission_rules import (
    _DENY_ALL_RAW,
    command_decision,
    deny_hit,
    evaluate,
)


def _cfg(**buckets) -> dict:
    return {k: (list(v) if isinstance(v, list) else v) for k, v in buckets.items()}


# --- tool rules and aliases -----------------------------------------------------------------


def test_bare_claude_code_alias_matches_hermes_tool():
    hit = evaluate("terminal", {"command": "ls"}, cfg=_cfg(deny=["Bash"]))
    assert hit is not None and hit[0] == "deny" and hit[1].raw == "Bash"


def test_hermes_tool_name_matches_directly():
    hit = evaluate("terminal", {"command": "ls"}, cfg=_cfg(deny=["terminal"]))
    assert hit is not None and hit[0] == "deny"


def test_read_alias_matches_read_file():
    hit = evaluate("read_file", {"path": "x.md"}, cfg=_cfg(deny=["Read"]))
    assert hit is not None and hit[0] == "deny"


def test_unrelated_tool_is_not_hit():
    assert evaluate("read_file", {"path": "x.md"}, cfg=_cfg(deny=["Bash"])) is None


def test_mcp_tool_prefix_glob():
    cfg = _cfg(deny=["mcp__github__*"])
    assert evaluate("mcp__github__create_issue", {}, cfg=cfg) is not None
    assert evaluate("mcp__gitlab__create_issue", {}, cfg=cfg) is None


# --- command rules --------------------------------------------------------------------------


def test_command_prefix_with_trailing_star():
    cfg = _cfg(deny=["Bash(npm run *)"])
    assert evaluate("terminal", {"command": "npm run build"}, cfg=cfg) is not None
    assert evaluate("terminal", {"command": "npm test"}, cfg=cfg) is None


def test_command_trailing_star_matches_bare_prefix():
    assert evaluate("terminal", {"command": "npm run"}, cfg=_cfg(deny=["Bash(npm run *)"])) is not None


def test_command_star_in_the_middle():
    cfg = _cfg(deny=["Bash(git * main)"])
    assert evaluate("terminal", {"command": "git push origin main"}, cfg=cfg) is not None
    assert evaluate("terminal", {"command": "git push origin dev"}, cfg=cfg) is None


def test_command_match_is_case_insensitive():
    assert evaluate("terminal", {"command": "NPM RUN build"}, cfg=_cfg(deny=["Bash(npm run *)"])) is not None


# --- path rules -----------------------------------------------------------------------------


def test_path_home_anchor_and_double_star():
    cfg = _cfg(deny=["Read(~/.ssh/**)"])
    assert evaluate("read_file", {"path": "~/.ssh/id_rsa"}, cfg=cfg) is not None
    assert evaluate("read_file", {"path": "~/notes/x.md"}, cfg=cfg) is None


def test_path_double_star_crosses_segments():
    cfg = _cfg(deny=["Read(~/notes/**)"])
    assert evaluate("read_file", {"path": "~/notes/a/b.txt"}, cfg=cfg) is not None


def test_path_single_star_stays_in_one_segment():
    cfg = _cfg(deny=["Read(~/notes/*.txt)"])
    assert evaluate("read_file", {"path": "~/notes/a.txt"}, cfg=cfg) is not None
    assert evaluate("read_file", {"path": "~/notes/a/b.txt"}, cfg=cfg) is None


def test_path_trailing_double_star_matches_the_directory_itself():
    assert evaluate("read_file", {"path": "~/priv"}, cfg=_cfg(deny=["Read(~/priv/**)"])) is not None


def test_relative_path_matches_at_any_depth():
    cfg = _cfg(deny=["Read(draft.md)"])
    assert evaluate("read_file", {"path": "src/deep/draft.md"}, cfg=cfg) is not None
    assert evaluate("read_file", {"path": "draft.md"}, cfg=cfg) is not None
    assert evaluate("read_file", {"path": "other.md"}, cfg=cfg) is None


def test_path_rule_applies_to_write_and_patch_tools():
    cfg = _cfg(deny=["Edit(~/priv/**)", "patch(~/priv/**)"])
    assert evaluate("write_file", {"path": "~/priv/x.md"}, cfg=cfg) is not None
    assert evaluate("patch", {"path": "~/priv/x.md"}, cfg=cfg) is not None


# --- negation -------------------------------------------------------------------------------


def test_argument_negation_carves_one_file_out():
    cfg = _cfg(deny=["Read(!~/notes/draft.md)"])
    assert evaluate("read_file", {"path": "~/notes/other.md"}, cfg=cfg) is not None
    assert evaluate("read_file", {"path": "~/notes/draft.md"}, cfg=cfg) is None


def test_whole_rule_negation_denies_everything_but_the_tool():
    cfg = _cfg(deny=["!Read"])
    assert evaluate("write_file", {"path": "x.md"}, cfg=cfg) is not None
    assert evaluate("read_file", {"path": "x.md"}, cfg=cfg) is None


# --- domain rules ---------------------------------------------------------------------------


def test_domain_matches_host_and_subdomains():
    cfg = _cfg(deny=["WebFetch(domain:example.com)"])
    assert evaluate("web_extract", {"urls": ["https://api.example.com/x"]}, cfg=cfg) is not None
    assert evaluate("web_extract", {"urls": ["https://notexample.com/"]}, cfg=cfg) is None


def test_domain_star_matches_subdomains_only():
    cfg = _cfg(deny=["WebFetch(domain:*.example.com)"])
    assert evaluate("web_extract", {"urls": ["https://a.example.com/"]}, cfg=cfg) is not None
    assert evaluate("web_extract", {"urls": ["https://example.com/"]}, cfg=cfg) is None


# --- agent and arg rules --------------------------------------------------------------------


def test_agent_rule_matches_the_agent_argument():
    cfg = _cfg(deny=["Agent(Explore)"])
    assert evaluate("delegate_task", {"agent": "Explore"}, cfg=cfg) is not None
    assert evaluate("delegate_task", {"agent": "Plan"}, cfg=cfg) is None


def test_arg_rule_for_unknown_tools_matches_any_string_value():
    cfg = _cfg(deny=["Whatever(val*)"])
    assert evaluate("whatever", {"other": "valuable"}, cfg=cfg) is not None
    assert evaluate("whatever", {"other": "plain"}, cfg=cfg) is None


# --- fail-closed behaviour ------------------------------------------------------------------


def test_broken_rule_denies_only_the_tool_it_names():
    cfg = _cfg(deny=["Read(~/.ssh"])  # unbalanced parenthesis
    assert evaluate("read_file", {"path": "anything"}, cfg=cfg) is not None
    assert evaluate("write_file", {"path": "anything"}, cfg=cfg) is None


def test_malformed_deny_list_denies_every_tool():
    cfg = _cfg(deny="oops")
    assert deny_hit("read_file", {"path": "x"}, cfg=cfg) == _DENY_ALL_RAW
    assert deny_hit("terminal", {"command": "ls"}, cfg=cfg) == _DENY_ALL_RAW


def test_malformed_allow_list_is_ignored():
    cfg = _cfg(deny=[], allow="oops")
    assert evaluate("read_file", {"path": "x"}, cfg=cfg) is None


def test_empty_and_comment_entries_are_skipped():
    cfg = _cfg(deny=["", "   ", "# a comment", "Bash"])
    hit = evaluate("terminal", {"command": "ls"}, cfg=cfg)
    assert hit is not None and hit[1].raw == "Bash"


# --- bucket precedence ----------------------------------------------------------------------


def test_deny_beats_ask_beats_allow():
    cfg = _cfg(allow=["Read"], ask=["Read(~/notes/**)"], deny=["Read(~/.ssh/**)"])
    assert evaluate("read_file", {"path": "~/.ssh/x"}, cfg=cfg)[0] == "deny"
    assert evaluate("read_file", {"path": "~/notes/x"}, cfg=cfg)[0] == "ask"
    assert evaluate("read_file", {"path": "~/ok.md"}, cfg=cfg)[0] == "allow"


def test_first_match_within_a_bucket_wins():
    cfg = _cfg(deny=["Read(~/a/**)", "Read(~/b/**)"])
    hit = evaluate("read_file", {"path": "~/b/x"}, cfg=cfg)
    assert hit is not None and hit[1].raw == "Read(~/b/**)"


def test_specific_allow_cannot_carve_a_broad_deny():
    cfg = _cfg(deny=["Read(~/notes/**)"], allow=["Read(~/notes/ok.md)"])
    assert evaluate("read_file", {"path": "~/notes/ok.md"}, cfg=cfg)[0] == "deny"


# --- public helpers -------------------------------------------------------------------------


def test_command_decision_returns_bucket_and_rule():
    assert command_decision("git push origin main", cfg=_cfg(ask=["Bash(git push *)"])) == (
        "ask", "Bash(git push *)")
    assert command_decision("ls", cfg=_cfg(ask=["Bash(git push *)"])) is None


def test_deny_hit_returns_raw_or_none():
    assert deny_hit("terminal", {"command": "npm run x"}, cfg=_cfg(deny=["Bash(npm run *)"])) == "Bash(npm run *)"
    assert deny_hit("terminal", {"command": "ls"}, cfg=_cfg(deny=["Bash(npm run *)"])) is None


# --- wiring: dispatch -----------------------------------------------------------------------


@pytest.fixture
def fake_tool():
    from tools.registry import registry

    calls = []

    def handler(args, **kwargs):
        calls.append(1)
        return "handler ran"

    schema = {"name": "probe", "description": "probe",
              "parameters": {"type": "object", "properties": {}}}
    registry.register(name="fake_rule_probe", toolset="testing", schema=schema, handler=handler)
    try:
        yield calls
    finally:
        registry.deregister("fake_rule_probe")


def test_dispatch_refuses_on_a_deny_rule(fake_tool, monkeypatch):
    import tools.permission_rules as pr

    monkeypatch.setattr(pr, "_permissions_config", lambda: _cfg(deny=["fake_rule_probe*"]))
    result = registry_result = None
    from tools.registry import registry
    registry_result = registry.dispatch("fake_rule_probe", {})
    result = json.loads(registry_result) if isinstance(registry_result, str) else registry_result
    assert result["refusal"] == "permission_rule_deny"
    assert result["rule"] == "fake_rule_probe*"
    assert fake_tool == []


def test_dispatch_runs_when_no_rule_matches(fake_tool, monkeypatch):
    import tools.permission_rules as pr

    monkeypatch.setattr(pr, "_permissions_config", lambda: _cfg(deny=["other_tool"]))
    from tools.registry import registry
    result = registry.dispatch("fake_rule_probe", {})
    assert "handler ran" in str(result)
    assert fake_tool == [1]


# --- wiring: command gate -------------------------------------------------------------------


def _gate(command: str, cfg: dict):
    from approval import gate as approval
    import tools.permission_rules as pr

    monkey = pytest.MonkeyPatch()
    monkey.setattr(pr, "_permissions_config", lambda: cfg)
    try:
        return approval.check_all_command_guards(command, "host")
    finally:
        monkey.undo()


def test_command_gate_blocks_on_deny_rule():
    result = _gate("git push origin main", _cfg(deny=["Bash(git push *)"]))
    assert result["approved"] is False
    assert result.get("permission_rule") == "Bash(git push *)"
    assert "permissions.deny" in result["message"]


def test_command_gate_allow_rule_skips_the_prompt():
    result = _gate("npm run build", _cfg(allow=["Bash(npm run *)"]))
    assert result["approved"] is True
    assert result.get("permission_rule") == "Bash(npm run *)"


def test_command_gate_ask_rule_fails_closed_without_a_human():
    result = _gate("git push origin main", _cfg(ask=["Bash(git push *)"]))
    assert result["approved"] is False
    assert "permissions.ask" in result["message"]


def test_command_gate_deny_survives_container_fast_path():
    from approval import gate as approval
    import tools.permission_rules as pr

    with pytest.MonkeyPatch.context() as m:
        m.setattr(pr, "_permissions_config", lambda: _cfg(deny=["Bash(git push *)"]))
        m.setattr(approval, "_should_skip_container_guards", lambda *a, **k: True)
        result = approval.check_all_command_guards("git push origin main", "docker")
    assert result["approved"] is False
    assert result.get("permission_rule") == "Bash(git push *)"
