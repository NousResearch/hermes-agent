"""Tests for the read-only dispatch boundary on unattended runs (OpenBot proactive/restriction
pattern, fail-closed): when an unattended context (cron / -q / webhook-style platform) has its
``*_read_only`` config flag on, ``ToolRegistry.dispatch`` refuses every tool that is not
positively read-only — writes, terminal, execute_code, delegation, messaging, and MCP servers
not in ``approvals.read_only_mcp_servers`` — with a governed refusal instead of executing.
"""

import json
from contextlib import contextmanager

import pytest

from tools.read_only_guard import (
    ReadOnlyPolicy,
    active_read_only_policy,
    bind_read_only_policy,
    is_read_only_allowed,
    mcp_server_of,
    policy_for_cron_job,
    read_only_guard,
    read_only_refusal,
    read_only_stub_description,
    unbind_read_only_policy,
)
from tools.registry import ToolRegistry


def _make_schema(name="t"):
    return {"name": name, "description": name, "parameters": {"type": "object", "properties": {}}}


CRON_POLICY = ReadOnlyPolicy(context="cron", allowed_mcp_servers=frozenset())


# =========================================================================
# Allowlist classification (positive list, fail-closed default)
# =========================================================================


class TestReadOnlyAllowlist:
    @pytest.mark.parametrize(
        "name",
        ["read_file", "search_files", "web_search", "web_extract", "vision_analyze",
         "session_search", "skill_view", "skills_list", "browser_snapshot",
         "browser_get_images", "browser_console", "read_terminal"],
    )
    def test_read_only_tools_allowed(self, name):
        assert is_read_only_allowed(name, CRON_POLICY)

    @pytest.mark.parametrize(
        "name",
        ["write_file", "patch", "terminal", "execute_code", "memory", "delegate_task",
         "clarify", "text_to_speech", "computer_use", "cronjob_manage", "todo_list",
         "kanban_create", "some_plugin_tool", "totally_unknown_tool"],
    )
    def test_effect_capable_or_unknown_tools_blocked(self, name):
        # Fail closed: anything not positively read-only is refused.
        assert not is_read_only_allowed(name, CRON_POLICY)


class TestMcpServerParsing:
    def test_double_underscore_server_extracted(self):
        assert mcp_server_of("mcp__healthcare__pubmed_search") == "healthcare"
        assert mcp_server_of("mcp__firecrawl__firecrawl_scrape") == "firecrawl"

    def test_single_underscore_legacy_prefix(self):
        assert mcp_server_of("mcp_foo_bar") == "foo"

    def test_non_mcp_name_has_no_server(self):
        assert mcp_server_of("read_file") == ""

    def test_mcp_blocked_by_default(self):
        assert not is_read_only_allowed("mcp__healthcare__pubmed_search", CRON_POLICY)

    def test_mcp_allowed_only_for_allowlisted_server(self):
        policy = ReadOnlyPolicy(context="cron", allowed_mcp_servers=frozenset({"healthcare"}))
        assert is_read_only_allowed("mcp__healthcare__pubmed_search", policy)
        assert not is_read_only_allowed("mcp__firecrawl__firecrawl_scrape", policy)


# =========================================================================
# Policy resolution from context + config
# =========================================================================


class TestPolicyResolution:
    def test_no_unattended_context_no_policy(self, monkeypatch):
        monkeypatch.setattr("tools.read_only_guard._detect_unattended_context", lambda: None)
        monkeypatch.setattr("tools.read_only_guard._approvals_config", lambda: {"cron_read_only": True})
        assert active_read_only_policy() is None

    def test_cron_context_with_flag_on(self, monkeypatch):
        monkeypatch.setattr("tools.read_only_guard._detect_unattended_context", lambda: "cron")
        monkeypatch.setattr(
            "tools.read_only_guard._approvals_config",
            lambda: {"cron_read_only": True, "read_only_mcp_servers": ["healthcare"]},
        )
        policy = active_read_only_policy()
        assert policy is not None and policy.context == "cron"
        assert "healthcare" in policy.allowed_mcp_servers

    def test_cron_flag_off_by_default(self, monkeypatch):
        monkeypatch.setattr("tools.read_only_guard._detect_unattended_context", lambda: "cron")
        monkeypatch.setattr("tools.read_only_guard._approvals_config", dict)
        assert active_read_only_policy() is None

    @pytest.mark.parametrize(
        "context,key",
        [("single_query", "single_query_read_only"), ("unattended", "unattended_read_only")],
    )
    def test_other_unattended_contexts(self, monkeypatch, context, key):
        monkeypatch.setattr("tools.read_only_guard._detect_unattended_context", lambda: context)
        monkeypatch.setattr("tools.read_only_guard._approvals_config", lambda: {key: True})
        policy = active_read_only_policy()
        assert policy is not None and policy.context == context

    def test_malformed_flag_fails_closed(self, monkeypatch):
        # A present-but-unparseable flag is treated as ON (restrictive), never silently off.
        monkeypatch.setattr("tools.read_only_guard._detect_unattended_context", lambda: "cron")
        monkeypatch.setattr("tools.read_only_guard._approvals_config", lambda: {"cron_read_only": "banana"})
        assert active_read_only_policy() is not None

    def test_malformed_mcp_list_fails_closed_to_empty(self, monkeypatch):
        monkeypatch.setattr("tools.read_only_guard._detect_unattended_context", lambda: "cron")
        monkeypatch.setattr(
            "tools.read_only_guard._approvals_config",
            lambda: {"cron_read_only": True, "read_only_mcp_servers": "healthcare"},
        )
        policy = active_read_only_policy()
        assert policy is not None and policy.allowed_mcp_servers == frozenset()

    def test_explicit_guard_overrides_detection(self, monkeypatch):
        monkeypatch.setattr("tools.read_only_guard._detect_unattended_context", lambda: None)
        monkeypatch.setattr("tools.read_only_guard._approvals_config", dict)
        assert active_read_only_policy() is None
        with read_only_guard(CRON_POLICY):
            assert active_read_only_policy() is CRON_POLICY
        assert active_read_only_policy() is None


# =========================================================================
# Refusal payload
# =========================================================================


class TestRefusalPayload:
    def test_refusal_is_governed_marker(self):
        out = json.loads(read_only_refusal("write_file", "cron"))
        assert out["refusal"] == "read_only_unattended"
        assert out["tool"] == "write_file"
        assert "read-only" in out["error"]
        assert "cron" in out["error"]


# =========================================================================
# Dispatch enforcement (the architectural choke point)
# =========================================================================


class TestDispatchEnforcement:
    def _registry(self, calls):
        reg = ToolRegistry()

        def handler(args, **kwargs):
            calls.append(args)
            return json.dumps({"ok": True})

        for name in ("write_file", "read_file", "mcp__healthcare__pubmed_search", "mcp__other__tool"):
            reg.register(name=name, toolset="core", schema=_make_schema(name), handler=handler)
        return reg

    def test_without_guard_everything_executes(self):
        calls = []
        reg = self._registry(calls)
        assert json.loads(reg.dispatch("write_file", {"path": "x"})) == {"ok": True}
        assert calls

    def test_guard_refuses_write_and_runs_read(self):
        calls = []
        reg = self._registry(calls)
        with read_only_guard(CRON_POLICY):
            refused = json.loads(reg.dispatch("write_file", {"path": "x"}))
            assert refused["refusal"] == "read_only_unattended"
            assert refused["tool"] == "write_file"
            assert calls == []  # handler never ran

            ok = json.loads(reg.dispatch("read_file", {"path": "x"}))
            assert ok == {"ok": True}
            assert len(calls) == 1

    def test_guard_mcp_allowlist(self):
        calls = []
        reg = self._registry(calls)
        policy = ReadOnlyPolicy(context="cron", allowed_mcp_servers=frozenset({"healthcare"}))
        with read_only_guard(policy):
            assert json.loads(reg.dispatch("mcp__healthcare__pubmed_search", {})) == {"ok": True}
            refused = json.loads(reg.dispatch("mcp__other__tool", {}))
            assert refused["refusal"] == "read_only_unattended"
        assert len(calls) == 1

    def test_guard_releases_after_context(self):
        calls = []
        reg = self._registry(calls)
        with read_only_guard(CRON_POLICY):
            reg.dispatch("write_file", {})
        assert json.loads(reg.dispatch("write_file", {})) == {"ok": True}
        assert len(calls) == 1


# =========================================================================
# Schema-level refusal stubs (model sees BLOCKED, not "unknown tool")
# =========================================================================


class TestStubDescription:
    def test_stub_names_tool_and_context(self):
        text = read_only_stub_description("write_file", "cron")
        assert "write_file" in text and "cron" in text
        assert "BLOCKED" in text and "read-only" in text.lower()

    def test_get_definitions_stubs_blocked_tools_only(self):
        reg = ToolRegistry()
        reg.register(name="write_file", toolset="s1", schema=_make_schema("write_file"),
                     handler=lambda args, **kw: json.dumps({"ok": True}))
        reg.register(name="read_file", toolset="s1", schema=_make_schema("read_file"),
                     handler=lambda args, **kw: json.dumps({"ok": True}))
        with read_only_guard(CRON_POLICY):
            defs = {d["function"]["name"]: d["function"] for d in reg.get_definitions({"write_file", "read_file"})}
        assert "BLOCKED" in defs["write_file"]["description"]
        assert "read-only run (cron)" in defs["write_file"]["description"]
        assert defs["read_file"]["description"] == "read_file"  # untouched

    def test_get_definitions_unchanged_without_policy(self, monkeypatch):
        monkeypatch.setattr("tools.read_only_guard._detect_unattended_context", lambda: None)
        reg = ToolRegistry()
        reg.register(name="write_file", toolset="s1", schema=_make_schema("write_file"),
                     handler=lambda args, **kw: json.dumps({"ok": True}))
        defs = reg.get_definitions({"write_file"})
        assert defs[0]["function"]["description"] == "write_file"


# =========================================================================
# Explicit policy bind (run starters) + per-job cron flag
# =========================================================================


class TestBindPolicy:
    def test_bind_unbind_roundtrip(self, monkeypatch):
        monkeypatch.setattr("tools.read_only_guard._detect_unattended_context", lambda: None)
        monkeypatch.setattr("tools.read_only_guard._approvals_config", dict)
        assert active_read_only_policy() is None
        token = bind_read_only_policy(CRON_POLICY)
        assert active_read_only_policy() is CRON_POLICY
        unbind_read_only_policy(token)
        assert active_read_only_policy() is None


class TestPolicyForCronJob:
    def test_absent_or_false_is_none(self, monkeypatch):
        monkeypatch.setattr("tools.read_only_guard._approvals_config", dict)
        assert policy_for_cron_job({}) is None
        assert policy_for_cron_job({"read_only": False}) is None
        assert policy_for_cron_job({"read_only": "off"}) is None

    def test_true_gives_cron_policy_with_configured_allowlist(self, monkeypatch):
        monkeypatch.setattr("tools.read_only_guard._approvals_config",
                            lambda: {"read_only_mcp_servers": ["healthcare"]})
        pol = policy_for_cron_job({"read_only": True})
        assert pol is not None and pol.context == "cron"
        assert pol.allowed_mcp_servers == frozenset({"healthcare"})

    def test_malformed_flag_fails_closed(self, monkeypatch):
        monkeypatch.setattr("tools.read_only_guard._approvals_config", dict)
        assert policy_for_cron_job({"read_only": "garbage"}) is not None  # ON, not silently off
        assert policy_for_cron_job({"read_only": 42}) is not None


# =========================================================================
# Coordination / side-effect tools are refused under the policy (step 4):
# delegate_task, clarify, messaging, browser/computer — handler never runs.
# =========================================================================


class TestCoordinationToolsRefused:
    @pytest.mark.parametrize("name", [
        "delegate_task", "clarify", "send_message", "computer_use",
        "execute_code", "terminal", "write_file", "patch", "memory",
    ])
    def test_effect_tools_refused_handler_not_called(self, name):
        calls = []
        reg = ToolRegistry()

        def handler(args, **kwargs):
            calls.append(name)
            return json.dumps({"ok": True})

        reg.register(name=name, toolset="core", schema=_make_schema(name), handler=handler)
        with read_only_guard(CRON_POLICY):
            refused = json.loads(reg.dispatch(name, {}))
        assert refused["refusal"] == "read_only_unattended"
        assert refused["tool"] == name
        assert calls == []

    def test_unknown_tool_also_refused(self):
        calls = []
        reg = ToolRegistry()
        reg.register(name="brand_new_plugin_tool", toolset="plugin-x",
                     schema=_make_schema("brand_new_plugin_tool"),
                     handler=lambda args, **kw: (calls.append(1), json.dumps({"ok": True}))[1])
        with read_only_guard(CRON_POLICY):
            refused = json.loads(reg.dispatch("brand_new_plugin_tool", {}))
        assert refused["refusal"] == "read_only_unattended"
        assert calls == []
