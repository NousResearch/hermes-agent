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
    is_read_only_allowed,
    mcp_server_of,
    read_only_guard,
    read_only_refusal,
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
