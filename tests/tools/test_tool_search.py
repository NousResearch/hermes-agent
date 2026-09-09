"""Tests for tools/deferral.py — progressive tool disclosure.

Coverage targets — these mirror the issues called out in the OpenClaw tool
search report. Every test that names an OpenClaw issue is the regression
guard that would have caught that specific failure mode.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, Any

import pytest


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _td(name: str, description: str = "", properties: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
            },
        },
    }


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


class TestConfigParsing:

    def test_defer_default_is_the_registered_list_and_a_user_list_replaces_it(self, caplog):
        """#116404: the curated deferral set lives in DEFAULT_CONFIG (so ``hermes config set``
        recognizes the key); a user list replaces it wholesale, [] keeps every tool eager, and a
        scalar is warned about (naming the expected shape) before falling back to the default."""
        from hermes_cli.config_defaults import DEFAULT_CONFIG
        from tools.deferral import ToolSearchConfig, _DEFAULT_DEFERRED_TOOLS

        configured = frozenset(DEFAULT_CONFIG["tools"]["tool_search"]["defer"])
        assert isinstance(DEFAULT_CONFIG["tools"]["tool_search"]["defer"], list) and configured
        assert _DEFAULT_DEFERRED_TOOLS == configured
        assert ToolSearchConfig.from_raw(None).effective_defer_tools == configured
        assert ToolSearchConfig.from_raw({"defer": ["terminal"]}).effective_defer_tools == {"terminal"}
        assert ToolSearchConfig.from_raw({"defer": []}).effective_defer_tools == set()

        with caplog.at_level("WARNING", logger="tools.deferral"):
            assert ToolSearchConfig.from_raw({"defer": "todo_list"}).effective_defer_tools == configured
        assert any(r.levelname == "WARNING" for r in caplog.records)

    def test_bool_true_maps_to_auto(self):
        from tools.deferral import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw(True)
        assert cfg.enabled == "auto"


    def test_search_limits_clamped(self):
        from tools.deferral import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw({
            "search_default_limit": 999,
            "max_search_limit": 999,
        })
        assert cfg.max_search_limit == 50
        assert cfg.search_default_limit <= cfg.max_search_limit


# ---------------------------------------------------------------------------
# Classification — the hard invariant: core tools NEVER defer.
# ---------------------------------------------------------------------------


class TestClassification:
    def test_core_tools_never_defer(self):
        """The critical invariant from the OpenClaw report."""
        from tools.deferral import is_deferrable_tool_name
        from tools.toolsets import _HERMES_CORE_TOOLS
        assert _HERMES_CORE_TOOLS
        for core_name in _HERMES_CORE_TOOLS:
            assert not is_deferrable_tool_name(core_name), (
                f"Core tool '{core_name}' must NEVER be deferrable"
            )

    def test_bridge_tools_never_defer(self):
        from tools.deferral import is_deferrable_tool_name, BRIDGE_TOOL_NAMES
        for name in BRIDGE_TOOL_NAMES:
            assert not is_deferrable_tool_name(name)

    def test_gui_surface_tools_never_defer(self):
        """Session-gated GUI tools stay direct and stay off the global core list."""
        from tools.registry import discover_builtin_tools, registry
        from tools.deferral import _DIRECT_SURFACE_TOOLSETS, is_deferrable_tool_name
        from tools.toolsets import _HERMES_CORE_TOOLS

        discover_builtin_tools()
        surface = [n for n, ts in registry.get_tool_to_toolset_map().items()
                   if ts in _DIRECT_SURFACE_TOOLSETS]
        assert surface
        for name in surface:
            assert not is_deferrable_tool_name(name), name
            assert name not in _HERMES_CORE_TOOLS


    def test_defer_override_restores_legacy_direct_gui(self):
        """tools.tool_search.defer: [] restores the everything-eager legacy:
        GUI tools alone no longer activate the bridge."""
        from tools.registry import discover_builtin_tools
        from tools.deferral import ToolSearchConfig, assemble_tool_defs

        discover_builtin_tools()
        names = {"read_window_below", "set_theme", "project_list"}
        assembled = assemble_tool_defs(
            [_td(name, f"GUI {name}") for name in names],
            context_length=200_000,
            config=ToolSearchConfig.from_raw({"enabled": "on", "defer": []}),
        )
        assert not assembled.activated
        assert {td["function"]["name"] for td in assembled.tool_defs} == names

    def test_core_working_set_never_defers_even_with_mcp_active(self):
        """The bridge activates for MCP, but working-set core tools (terminal,
        files, memory...) stay direct — the deferral set is the CURATED list,
        not all of core."""
        from tools.registry import discover_builtin_tools, registry
        from tools.deferral import (
            BRIDGE_TOOL_NAMES,
            ToolSearchConfig,
            assemble_tool_defs,
        )

        discover_builtin_tools()
        mcp_name = "mcp_gui_surface_probe"
        registry.register(
            name=mcp_name,
            handler=lambda args, **kw: "{}",
            schema=_td(mcp_name, "Deferred MCP capability")["function"],
            toolset="mcp-gui-surface-probe",
        )

        assembled = assemble_tool_defs(
            [
                _td("terminal", "Run a command"),
                _td("memory", "Persistent memory"),
                _td("computer_use", "Drive the OS"),
                _td(mcp_name, "Deferred MCP capability"),
            ],
            context_length=200_000,
            config=ToolSearchConfig.from_raw({"enabled": "on"}),
        )
        names = {td["function"]["name"] for td in assembled.tool_defs}

        assert assembled.activated
        assert mcp_name not in names
        assert BRIDGE_TOOL_NAMES <= names
        assert {"terminal", "memory"} <= names
        # computer_use IS in the curated defer set → behind the bridge.
        assert "computer_use" not in names



    def test_classify_keeps_unknown_in_visible(self):
        """A tool we can't classify stays visible — never silently dropped.

        This is the OpenClaw #84141 regression guard (cron lost ``exec``
        because it wasn't in the catalog).
        """
        from tools.deferral import classify_tools
        # Build a tool def for something we don't have a registry entry for.
        defs = [_td("xx_unknown_tool", "Unknown tool")]
        visible, deferrable = classify_tools(defs)
        names = {(td.get("function") or {}).get("name") for td in visible}
        assert "xx_unknown_tool" in names
        assert deferrable == []


# ---------------------------------------------------------------------------
# Token estimation + threshold gate
# ---------------------------------------------------------------------------


class TestThresholdGate:
    def test_off_never_activates(self):
        from tools.deferral import ToolSearchConfig, should_activate
        cfg = ToolSearchConfig.from_raw({"enabled": "off"})
        assert not should_activate(cfg, deferrable_tokens=1_000_000, context_length=200_000)


    def test_token_estimate_proportional_to_schema_size(self):
        from tools.deferral import estimate_tokens_from_schemas
        small = [_td("a", "x")]
        big = [_td(f"name_{i}", f"description for tool {i} " * 20,
                   {"q": {"type": "string", "description": "search query " * 10}})
               for i in range(10)]
        small_t = estimate_tokens_from_schemas(small)
        big_t = estimate_tokens_from_schemas(big)
        assert big_t > small_t * 10


# ---------------------------------------------------------------------------
# Retrieval (BM25, rarest-token admission)
# ---------------------------------------------------------------------------


class TestRetrieval:
    def _fake_catalog(self):
        """Build a catalog directly without touching the registry."""
        from tools.deferral import CatalogEntry
        from tools.tool_search_catalog import _tokenize, _entry_search_text
        defs = [
            _td("github_create_issue", "Open a new issue in a GitHub repository",
                {"title": {"type": "string"}, "body": {"type": "string"}}),
            _td("github_search_repos", "Search GitHub for matching repositories",
                {"query": {"type": "string"}}),
            _td("slack_send_message", "Post a message into a Slack channel",
                {"channel": {"type": "string"}, "text": {"type": "string"}}),
            _td("calendar_create_event", "Add an event to the user's calendar",
                {"title": {"type": "string"}, "start": {"type": "string"}}),
        ]
        catalog = []
        for d in defs:
            fn = d["function"]
            e = CatalogEntry(
                name=fn["name"], description=fn["description"],
                schema=d, source="mcp", source_name="mcp-test",
            )
            e._tokens = _tokenize(_entry_search_text(d))
            catalog.append(e)
        return catalog

    def test_search_finds_relevant_tool(self):
        from tools.deferral import search_catalog
        hits = search_catalog(self._fake_catalog(), "create a github issue", limit=3)
        names = [h.name for h in hits]
        assert names[0] == "github_create_issue"


    def test_search_respects_limit(self):
        from tools.deferral import search_catalog
        hits = search_catalog(self._fake_catalog(), "github", limit=1)
        assert len(hits) <= 1


class TestRelevanceFloor:
    """Coverage floor layered on the rarest-token gate.

    The gate stops a query whose intent word no tool carries. It does not stop a long
    hunt whose every word exists SOMEWHERE in the catalog while no single tool carries
    more than one of them; those must return nothing rather than a plausible-looking
    list the model rephrases against forever.
    """

    def _catalog(self):
        from tools.deferral import build_catalog
        defs = [
            _td("github_rerun_failed_workflow_run_jobs",
                "Re-run failed jobs in a workflow run",
                {"run_id": {"type": "string"}}),
            _td("github_create_issue", "Open a new issue in a GitHub repository",
                {"title": {"type": "string"}, "body": {"type": "string"}}),
            _td("github_list_issues", "List issues in a repository",
                {"repo": {"type": "string"}}),
            _td("slack_send_message", "Post a message into a Slack channel",
                {"channel": {"type": "string"}, "text": {"type": "string"}}),
            # Every hunt word below is answerable by SOME document, none by one
            # document — the production catalog shape behind the 216-search trace.
            _td("gist_save_snippet", "Save a shell command snippet as a gist",
                {"content": {"type": "string"}}),
            _td("codeql_scan", "Scan code for vulnerabilities and execute analysis",
                {"repo": {"type": "string"}}),
        ]
        return build_catalog(defs)

    def test_incidental_single_term_match_is_filtered(self):
        # Every term answerable (each in exactly one document), so the rarest-token
        # gate admits the tool sharing that one word; the floor must not.
        from tools.deferral import search_catalog
        hits = search_catalog(self._catalog(), "run shell command execute code", limit=5)
        assert hits == []

    def test_short_queries_are_untouched(self):
        # Below 4 answerable terms wording legitimately differs by a word.
        from tools.deferral import search_catalog
        hits = search_catalog(self._catalog(), "list issues", limit=5)
        assert any(h.name == "github_list_issues" for h in hits)
        hits = search_catalog(self._catalog(), "send message", limit=5)
        assert any(h.name == "slack_send_message" for h in hits)

    def test_long_query_with_real_coverage_still_matches(self):
        from tools.deferral import search_catalog
        hits = search_catalog(
            self._catalog(), "create issue github repository title", limit=5)
        assert hits and hits[0].name == "github_create_issue"
        assert all(h.name != "github_rerun_failed_workflow_run_jobs" for h in hits)

    def test_exact_name_match_bypasses_coverage(self):
        from tools.deferral import search_catalog
        hits = search_catalog(self._catalog(), "github_create_issue", limit=5)
        assert hits and hits[0].name == "github_create_issue"


# ---------------------------------------------------------------------------
# Assembly — the full passthrough/activate decision.
# ---------------------------------------------------------------------------


class TestAssembly:
    def test_no_deferrable_returns_unchanged(self):
        """Pure-core toolset: pass-through, no bridge tools added."""
        from tools.deferral import assemble_tool_defs, ToolSearchConfig
        defs = [_td("terminal", "Run shell"), _td("read_file", "Read a file")]
        result = assemble_tool_defs(
            defs,
            context_length=200_000,
            config=ToolSearchConfig.from_raw({"enabled": "on"}),
        )
        assert not result.activated
        assert {t["function"]["name"] for t in result.tool_defs} == {"terminal", "read_file"}

    def test_idempotent_when_bridge_already_present(self):
        from tools.deferral import assemble_tool_defs, ToolSearchConfig
        defs = [_td("terminal", "Run shell"), _td("tool_search", "old")]
        result = assemble_tool_defs(
            defs,
            context_length=200_000,
            config=ToolSearchConfig.from_raw({"enabled": "off"}),
        )
        names = [(t["function"]["name"]) for t in result.tool_defs]
        # The pre-existing tool_search was stripped (it would be re-injected if
        # activation happened; here it didn't).
        assert "tool_search" not in names


# ---------------------------------------------------------------------------
# Bridge dispatch
# ---------------------------------------------------------------------------


class TestBridgeDispatch:
    def test_tool_search_requires_queries(self):
        from tools.deferral import dispatch_tool_search
        result = dispatch_tool_search({}, current_tool_defs=[])
        assert "error" in json.loads(result)

    def test_tool_search_rejects_empty_and_overcap_queries(self):
        from tools import deferral as tool_search

        cfg = tool_search.ToolSearchConfig.from_raw({})
        assert "error" in json.loads(tool_search.dispatch_tool_search(
            {"queries": []}, current_tool_defs=[], config=cfg))
        assert "error" in json.loads(tool_search.dispatch_tool_search(
            {"queries": ["  ", ""]}, current_tool_defs=[], config=cfg))
        over = ["q"] * (tool_search._MAX_QUERIES_PER_CALL + 1)
        parsed = json.loads(tool_search.dispatch_tool_search(
            {"queries": over}, current_tool_defs=[], config=cfg))
        assert "error" in parsed

    def test_empty_search_keeps_connected_sources_discoverable(self):
        from tools.registry import registry
        from tools.deferral import dispatch_tool_search

        name = "recovery_catalog_create_record"
        tool_def = _td(name, "Create a record in the connected catalog service.")
        registry.register(
            name=name,
            handler=lambda args, **kwargs: "{}",
            schema=tool_def,
            toolset="mcp-recovery-catalog",
        )

        result = json.loads(dispatch_tool_search(
            {"queries": ["unrelated vocabulary"]},
            current_tool_defs=[tool_def],
        ))

        [group] = result["results"]
        assert group["query"] == "unrelated vocabulary"
        assert group["matches"] == []
        assert result["tools"] == {}
        assert result["total_available"] == 1
        assert group["available_sources"] == [
            {"name": "recovery-catalog", "tool_count": 1},
        ]
        assert group["hint"]
        assert "available_sources" not in result


    def test_resolve_underlying_call_parses_object_args(self):
        from tools.deferral import resolve_underlying_call
        _name, _args, err = resolve_underlying_call({
            "name": "unknown_xxx",
            "arguments": {"foo": "bar"},
        })
        # Will fail classification because unknown_xxx isn't deferrable.
        assert err is not None


    def test_resolve_underlying_call_rejects_recursion(self):
        """tool_call cannot invoke tool_call itself."""
        from tools.deferral import resolve_underlying_call, TOOL_CALL_NAME
        _name, _args, err = resolve_underlying_call({
            "name": TOOL_CALL_NAME,
            "arguments": {},
        })
        assert err is not None

    @pytest.mark.parametrize("raw_args", ["", "  \n", None])
    def test_resolve_underlying_call_treats_blank_arguments_as_no_arguments(self, raw_args):
        """An OpenAI-compatible gateway emitting ``arguments: ""`` for a parameterless deferred tool
        must execute with {} instead of looping on a JSON parse error (#83937); malformed
        non-blank arguments still fail closed."""
        from tools.deferral import resolve_underlying_call
        name, args, err = resolve_underlying_call({"calls": [{"name": "todo_list", "arguments": raw_args}]})
        assert (name, args, err) == ("todo_list", {}, None)
        _, _, err = resolve_underlying_call({"calls": [{"name": "todo_list", "arguments": '{"todos": ['}]})
        assert err


# ---------------------------------------------------------------------------
# End-to-end via the real handle_function_call (smoke test).
# ---------------------------------------------------------------------------


class TestHandleFunctionCallIntegration:

    def test_tool_search_emits_one_terminal_hook(self, monkeypatch):
        """Inline bridge results still complete the tool lifecycle."""
        from tools import calls as call_path
        from hermes_cli import lifecycle
        from tools import deferral as tool_search

        events = []
        monkeypatch.setattr(
            lifecycle,
            "has_hook",
            lambda name: name == "post_tool_call",
        )
        monkeypatch.setattr(
            lifecycle,
            "invoke_hook",
            lambda name, **kwargs: events.append((name, kwargs)),
        )
        monkeypatch.setattr(
            tool_search,
            "dispatch_tool_search",
            lambda *args, **kwargs: json.dumps({"results": []}),
        )

        result = call_path.handle_function_call(
            function_name="tool_search",
            function_args={"queries": ["private-query"]},
            session_id="private-session",
            task_id="private-task",
            turn_id="private-turn",
            api_request_id="private-request",
            tool_call_id="private-call",
        )

        assert json.loads(result) == {"results": []}
        assert len(events) == 1
        hook_name, payload = events[0]
        assert hook_name == "post_tool_call"
        assert payload["status"] == "ok"
        assert payload["turn_id"] == "private-turn"
        assert payload["api_request_id"] == "private-request"
        assert payload["tool_call_id"] == "private-call"


class TestRegression_OpenClawCron84141:
    """Regression guard for the OpenClaw cron-tool-loss class of bug.

    OpenClaw #84141: ``toolsAllow: ["exec"]`` on an isolated cron turn
    resulted in the agent receiving only ``sessions_send`` — the catalog
    builder silently dropped the requested core tool.

    Our defense: core tools are NEVER deferred. This test exercises the
    full assembly pipeline with a mixed core+MCP toolset and asserts that
    every core tool survives.
    """


    def test_unwrap_rejects_core_tool_attempt(self):
        """Even if the model tries to invoke a core tool through tool_call,
        we reject the call and tell the model to use it directly."""
        from tools.deferral import resolve_underlying_call
        _, _, err = resolve_underlying_call({
            "name": "terminal",
            "arguments": {"command": "echo hi"},
        })
        assert err is not None


class TestRegression_ToolsetScoping:
    """A restricted-toolset session must not see or invoke out-of-scope tools.

    The bug: the bridge dispatch and the tool_executor unwrap read the
    catalog from the *global* registry (get_tool_definitions with no
    toolset scope = "start with everything"), so a session scoped to one
    MCP server could tool_search the entire process registry and tool_call
    any plugin tool it was never granted. registry.dispatch() has no
    enabled_tools gate for non-execute_code tools, so the out-of-scope tool
    actually ran.

    The fix threads the session's enabled/disabled toolsets into the bridge
    dispatch (tools.calls.handle_function_call) and the executor unwrap
    (agent.tool_executor), scoping both the searchable catalog and the
    invocable set to the session's own toolsets.
    """

    @staticmethod
    def _register(name, toolset):
        from tools.registry import registry

        def _handler(args, task_id=None, **kw):
            return json.dumps({"ok": True, "tool": name})

        registry.register(
            name=name,
            handler=_handler,
            schema=_td(name, f"desc for {name}", {"repo": {"type": "string"}}),
            toolset=toolset,
        )

    def test_search_catalog_is_scoped_to_session_toolsets(self):
        from tools import calls as call_path

        for i in range(12):
            self._register(f"mcp_scoped_gh_{i}", "mcp-scoped-gh")
        self._register("scoped_oos_plugin", "scopedoosplugin")

        # tool_search scoped to the github toolset must not count the
        # out-of-scope plugin tool (or any of the host registry).
        result = call_path.handle_function_call(
            function_name="tool_search",
            function_args={"queries": ["mcp_scoped_gh"], "limit": 5},
            enabled_toolsets=["mcp-scoped-gh"],
        )
        parsed = json.loads(result)
        assert parsed["total_available"] == 12, (
            f"expected scoped catalog of 12, got {parsed['total_available']} "
            "— catalog leaked tools outside the session's toolsets"
        )
        hit_names = set(parsed["tools"])
        assert hit_names == {n for g in parsed["results"] for n in g["matches"]}
        assert "scoped_oos_plugin" not in hit_names


    def test_scoped_deferrable_names_helper(self):
        from tools.deferral import scoped_deferrable_names

        self._register("mcp_helper_op", "mcp-helper")
        from tools import schemas as tool_schemas
        defs = tool_schemas.get_tool_definitions(
            enabled_toolsets=["mcp-helper"],
            quiet_mode=True,
            skip_tool_search_assembly=True,
        )
        names = scoped_deferrable_names(defs)
        assert "mcp_helper_op" in names
        # core tools are never deferrable
        assert "terminal" not in names


# ---------------------------------------------------------------------------
# Catalog listing (skills-style progressive disclosure)
# ---------------------------------------------------------------------------


class TestCatalogListing:


    def test_default_listing_cap_bounds_fixed_catalog_overhead(self):
        """The default manifest must not grow back to the old 20K-token cap."""
        from tools.registry import registry
        from tools.deferral import (
            ToolSearchConfig,
            assemble_tool_defs,
            estimate_tokens_from_schemas,
        )

        defs = []
        for i in range(500):
            name = f"lean_catalog_tool_{i:04d}"
            registry.register(
                name=name,
                handler=lambda args, **kwargs: "{}",
                schema=_td(name, "Perform a deliberately verbose connected service action."),
                toolset="mcp-lean-catalog",
            )
            defs.append(_td(name, "Perform a deliberately verbose connected service action."))

        cfg = ToolSearchConfig.from_raw(None)
        result = assemble_tool_defs(defs, context_length=1_000_000, config=cfg)
        search = next(
            td for td in result.tool_defs
            if td["function"]["name"] == "tool_search"
        )
        description_tokens = estimate_tokens_from_schemas([search])
        # Includes the bridge schema around the listing, so allow modest
        # framing overhead above the 4K listing budget.
        assert description_tokens < 4500
        assert result.listing_form in {"names", "groups", "mixed"}

    def test_builtin_catalog_lines_are_whole_first_sentences(self):
        """A catalog line is the first sentence; a clipped one hides what the tool does."""
        from tools.registry import discover_builtin_tools, registry
        from tools.tool_search_catalog import _short_desc

        discover_builtin_tools()
        clipped = {}
        for entry in registry.get_all_entries():
            if not getattr(entry.handler, "__module__", "").startswith("tools."):
                continue
            schema = dict(entry.schema)
            if entry.dynamic_schema_overrides:
                schema.update(entry.dynamic_schema_overrides() or {})
            line = _short_desc(schema.get("description", ""))
            if line.endswith("…"):
                clipped[entry.name] = line
        assert clipped == {}

    def test_image_generate_catalog_line_names_edit_refs_and_configured_model(self):
        """The deferred image_generate line must say it edits with references on the
        configured model, or agents bypass it with direct provider scripts."""
        from unittest.mock import patch

        import tools.image_generation_tool as ig
        from tools.tool_search_catalog import _short_desc

        model = next(m for m, meta in ig.FAL_MODELS.items()
                     if meta.get("edit_endpoint") and int(meta.get("max_reference_images") or 0) > 1)
        with patch.object(ig, "_resolve_fal_model", return_value=(model, ig.FAL_MODELS[model])), \
                patch.object(ig, "_read_configured_image_provider", return_value=None):
            line = _short_desc(ig._build_dynamic_image_schema()["description"])
        assert not line.endswith("…")
        for phrase in ("edit", "reference image", "configured model"):
            assert phrase in line



    @staticmethod
    def _register(name):
        from tools.registry import registry

        def _handler(args, task_id=None, **kw):
            return json.dumps({"ok": True})

        registry.register(
            name=name,
            handler=_handler,
            schema=_td(name, "Deferred capability description.")["function"],
            toolset="mcp-listingtest",
        )


    def test_assembly_listing_off_keeps_legacy_description(self):
        from tools.deferral import assemble_tool_defs, ToolSearchConfig
        for i in range(30):
            self._register(f"mcp_x_{i}")
        defs = [_td(f"mcp_x_{i}", "Deferred.") for i in range(30)]
        result = assemble_tool_defs(
            defs, context_length=1000,
            config=ToolSearchConfig.from_raw({"enabled": "on", "listing": "off"}),
        )
        assert result.activated
        search = next(t for t in result.tool_defs if t["function"]["name"] == "tool_search")
        assert "mcp_x_0" not in search["function"]["description"]


class TestDeferredCallSchemaProbe:
    """Blind tool_call invocations missing required arguments must return
    the tool's parameter schema instead of dispatching into an opaque
    downstream failure (port of nearai/ironclaw#5149's describe-first fix).

    A deferred tool's schema is invisible until tool_describe is called, so
    models routinely invoke deferred tools by name alone. Pre-fix, that
    produced ``KeyError: 'document_id'``-style errors that teach the model
    nothing; post-fix, the probe returns the schema so the model repairs
    the call in one round-trip. Valid calls dispatch untouched.
    """

    @staticmethod
    def _register(name, toolset, required=("document_id",)):
        from tools.registry import registry

        def _handler(args, task_id=None, **kw):
            # Simulates a tool that crashes opaquely on a missing required arg.
            return json.dumps({"ok": True, "doc": args["document_id"]})

        params = {
            "type": "object",
            "properties": {
                "document_id": {"type": "string", "description": "Doc id"},
                "format": {"type": "string"},
            },
            "required": list(required),
        }
        registry.register(
            name=name,
            handler=_handler,
            schema={"name": name, "description": f"desc {name}",
                    "parameters": params},
            toolset=toolset,
        )

    @staticmethod
    def _register_schema(name, toolset, params, calls):
        from tools.registry import registry

        def _handler(args, task_id=None, **kw):
            calls.append(args)
            return json.dumps({"ok": True, "args": args})

        registry.register(
            name=name,
            handler=_handler,
            schema={"name": name, "description": f"desc {name}",
                    "parameters": params},
            toolset=toolset,
        )

    def test_validator_returns_schema_for_missing_required(self):
        from tools.deferral import validate_deferred_call_args

        self._register("mcp_probe_docs_get", "mcp-probe")
        err = validate_deferred_call_args("mcp_probe_docs_get", {})
        assert err is not None
        parsed = json.loads(err)
        assert "document_id" in parsed["error"]
        assert parsed["parameters"]["required"] == ["document_id"]
        assert "document_id" in parsed["parameters"]["properties"]


    def test_validator_never_blocks_unvalidatable_tools(self):
        from tools.deferral import validate_deferred_call_args

        # Unknown tool → no schema → dispatch (downstream scope gate handles it).
        assert validate_deferred_call_args("mcp_no_such_tool_xyz", {}) is None


    def test_valid_tool_call_still_dispatches(self):
        from tools import calls as call_path

        self._register("mcp_probe_valid_op", "mcp-probe-valid")
        result = json.loads(call_path.handle_function_call(
            function_name="tool_call",
            function_args={"name": "mcp_probe_valid_op",
                           "arguments": {"document_id": "abc"}},
            enabled_toolsets=["mcp-probe-valid"],
        ))
        assert result.get("ok") is True
        assert result.get("doc") == "abc"

    def test_invalid_enum_is_blocked_before_dispatch(self):
        from tools import calls as call_path

        calls = []
        name = "mcp_probe_enum_validation"
        toolset = "mcp-probe-enum-validation"
        self._register_schema(name, toolset, {
            "type": "object",
            "properties": {
                "priority": {"type": "string", "enum": ["low", "high"]},
            },
            "required": ["priority"],
        }, calls)

        result = json.loads(call_path.handle_function_call(
            function_name="tool_call",
            function_args={"name": name, "arguments": {"priority": "urgent"}},
            enabled_toolsets=[toolset],
        ))

        assert calls == []
        assert result["path"] == "arguments.priority"
        assert result["constraint"] == "enum"

    @pytest.mark.parametrize(
        ("suffix", "arguments", "expected_path", "expected_constraint"),
        [
            (
                "nested_type",
                {"options": {"count": "not-an-integer"}},
                "arguments.options.count",
                "type",
            ),
            (
                "nested_required",
                {"options": {}},
                "arguments.options",
                "required",
            ),
            (
                "nested_extra",
                {"options": {"count": 1, "extra": True}},
                "arguments.options",
                "additionalProperties",
            ),
        ],
    )
    def test_validator_reports_nested_constraint_path(
        self, suffix, arguments, expected_path, expected_constraint,
    ):
        from tools.deferral import validate_deferred_call_args

        calls = []
        name = f"mcp_probe_{suffix}"
        self._register_schema(name, "mcp-probe-nested", {
            "type": "object",
            "properties": {
                "options": {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "required": ["count"],
                    "additionalProperties": False,
                },
            },
            "required": ["options"],
        }, calls)

        result = json.loads(validate_deferred_call_args(name, arguments))

        assert result["path"] == expected_path
        assert result["constraint"] == expected_constraint

    def test_coercible_arguments_validate_then_dispatch_repaired(self):
        from tools import calls as call_path

        calls = []
        name = "mcp_probe_coercion_validation"
        toolset = "mcp-probe-coercion-validation"
        self._register_schema(name, toolset, {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"],
        }, calls)

        result = json.loads(call_path.handle_function_call(
            function_name="tool_call",
            function_args={"name": name, "arguments": {"count": "42"}},
            enabled_toolsets=[toolset],
        ))

        assert result["ok"] is True
        assert calls == [{"count": 42}]

    def test_nullable_extension_remains_accepted(self):
        from tools import calls as call_path

        calls = []
        name = "mcp_probe_nullable_validation"
        toolset = "mcp-probe-nullable-validation"
        self._register_schema(name, toolset, {
            "type": "object",
            "properties": {"value": {"type": "string", "nullable": True}},
            "required": ["value"],
        }, calls)

        result = json.loads(call_path.handle_function_call(
            function_name="tool_call",
            function_args={"name": name, "arguments": {"value": None}},
            enabled_toolsets=[toolset],
        ))

        assert result["ok"] is True
        assert calls == [{"value": None}]

    @pytest.mark.parametrize(("name", "arguments"), [
        ("clarify", {"questions": [{"question": f"q{n}"} for n in range(6)]}),
        ("read_file", {"path": "notes.txt", "limit": 5000}),
        ("web_extract", {"urls": [f"https://example.com/{n}" for n in range(6)]}),
        ("web_search", {"query": "hermes", "limit": 500}),
    ])
    def test_built_in_tool_applies_its_own_maximums_and_list_size_limits(self, name, arguments):
        """A built-in handler cuts or refuses a number or a list above its limit on a direct call,
        so the same value sent through tool_call reaches that handler instead of being refused."""
        import tools.schemas  # registers the built-in tools
        from tools.deferral import validate_deferred_call_args

        assert validate_deferred_call_args(name, arguments) is None

    @pytest.mark.parametrize(("name", "arguments", "constraint"), [
        ("vision_analyze", {"image_url": "chart.png", "question": "What is shown?", "region": [0, 0, 10, 10, 10]},
         "maxItems"),
        ("clarify", {"questions": []}, "minItems"),
        ("process_manage", {"action": "log", "session_id": "proc_x", "limit": -1}, "minimum"),
        ("web_search", {"query": "hermes", "limit": 0}, "minimum"),
    ])
    def test_built_in_shape_and_minimum_are_still_refused(self, name, arguments, constraint):
        """A fixed-length list is a shape. 0 or -1 often means "all" to a model, and
        process_manage's log handler would slice it (-1 drops the last line)."""
        import tools.schemas  # registers the built-in tools
        from tools.deferral import validate_deferred_call_args

        assert json.loads(validate_deferred_call_args(name, arguments))["constraint"] == constraint

    def test_limit_the_tool_does_not_own_is_still_refused(self, monkeypatch):
        import tools.schemas  # registers the built-in tools
        from tools.registry import registry
        from tools.deferral import validate_deferred_call_args

        self._register_schema("mcp_probe_bound_validation", "mcp-probe-bound", {
            "type": "object",
            "properties": {"count": {"type": "integer", "maximum": 5}},
        }, [])
        refusal = json.loads(validate_deferred_call_args("mcp_probe_bound_validation", {"count": 9}))
        assert refusal["constraint"] == "maximum"

        # video_generate's duration range comes from the active backend, and the
        # OpenAI-compatible provider forwards the raw value (seconds=30 to a 1-10 model).
        video = registry.get_entry("video_generate")
        served = {"parameters": {"type": "object", "required": ["prompt"], "properties": {
            "prompt": {"type": "string"}, "duration": {"type": "integer", "minimum": 1, "maximum": 10}}}}
        monkeypatch.setattr(video, "check_fn", lambda: True)
        monkeypatch.setattr(video, "dynamic_schema_overrides", lambda: served)
        refusal = json.loads(validate_deferred_call_args("video_generate", {"prompt": "a lighthouse", "duration": 30}))
        assert refusal["constraint"] == "maximum"

        # A description built per session leaves the tool's own limit with its handler.
        monkeypatch.setattr(registry.get_entry("read_file"), "dynamic_schema_overrides",
                            lambda: {"description": "Read a file."})
        assert validate_deferred_call_args("read_file", {"path": "notes.txt", "limit": 5000}) is None

    def test_schema_normalization_preserves_literal_enum_objects(self):
        from tools.deferral import validate_deferred_call_args

        calls = []
        name = "mcp_probe_literal_enum_validation"
        enum_value = {"nullable": True, "$ref": "literal-not-a-schema"}
        self._register_schema(name, "mcp-probe-literal-enum", {
            "type": "object",
            "properties": {"value": {"enum": [enum_value]}},
            "required": ["value"],
        }, calls)

        assert validate_deferred_call_args(name, {"value": enum_value}) is None

    def test_malformed_schema_fails_open(self):
        from tools import calls as call_path

        calls = []
        name = "mcp_probe_malformed_validation"
        toolset = "mcp-probe-malformed-validation"
        self._register_schema(name, toolset, {
            "type": "object",
            "properties": {"value": {"type": "not-a-json-schema-type"}},
        }, calls)

        result = json.loads(call_path.handle_function_call(
            function_name="tool_call",
            function_args={"name": name, "arguments": {"value": "kept"}},
            enabled_toolsets=[toolset],
        ))

        assert result["ok"] is True
        assert calls == [{"value": "kept"}]

    def test_external_ref_fails_open_without_resolution(self):
        from tools.deferral import validate_deferred_call_args

        calls = []
        name = "mcp_probe_external_ref_validation"
        self._register_schema(name, "mcp-probe-external-ref", {
            "type": "object",
            "properties": {
                "payload": {"$ref": "https://example.invalid/schema.json"},
            },
        }, calls)

        assert validate_deferred_call_args(name, {"payload": {"anything": True}}) is None

# ---------------------------------------------------------------------------
# Additional coverage for uncovered paths
# ---------------------------------------------------------------------------


class TestSafeIntFloat:
    def test_clamped_int_valid(self):
        from tools.tool_search import _clamped_int
        assert _clamped_int("42", 0, 0, 100) == 42
        assert _clamped_int(42, 0, 0, 100) == 42

    def test_clamped_int_fallback_on_type_error(self):
        from tools.tool_search import _clamped_int
        assert _clamped_int(None, 7, 0, 100) == 7

    def test_clamped_int_fallback_on_value_error(self):
        from tools.tool_search import _clamped_int
        assert _clamped_int("abc", 7, 0, 100) == 7

    def test_clamped_int_clamps_to_bounds(self):
        from tools.tool_search import _clamped_int
        assert _clamped_int(500, 7, 0, 100) == 100
        assert _clamped_int(-5, 7, 0, 100) == 0

    def test_safe_float_valid(self):
        from tools.tool_search import _safe_float
        assert _safe_float("3.14", 0.0) == 3.14

    def test_safe_float_fallback_on_type_error(self):
        from tools.tool_search import _safe_float
        assert _safe_float(None, 1.0) == 1.0

    def test_safe_float_fallback_on_value_error(self):
        from tools.tool_search import _safe_float
        assert _safe_float("abc", 1.0) == 1.0


class TestConfigParsingExtra:
    def test_string_true_maps_to_on(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw({"enabled": "true"})
        assert cfg.enabled == "on"

    def test_string_1_maps_to_on(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw({"enabled": "1"})
        assert cfg.enabled == "on"

    def test_string_yes_maps_to_on(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw({"enabled": "yes"})
        assert cfg.enabled == "on"

    def test_string_false_maps_to_off(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw({"enabled": "false"})
        assert cfg.enabled == "off"

    def test_string_0_maps_to_off(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw({"enabled": "0"})
        assert cfg.enabled == "off"

    def test_string_no_maps_to_off(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw({"enabled": "no"})
        assert cfg.enabled == "off"

    def test_search_default_limit_capped_by_max(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw({
            "search_default_limit": 100,
            "max_search_limit": 10,
        })
        assert cfg.search_default_limit == 10
        assert cfg.max_search_limit == 10

    def test_non_dict_non_bool_raw(self):
        from tools.tool_search import ToolSearchConfig
        cfg = ToolSearchConfig.from_raw("just a string")
        assert cfg.enabled == "auto"


class TestClassifySource:
    def test_unknown_tool_returns_other(self):
        from tools.tool_search_catalog import _classify_source
        source, source_name = _classify_source("xx_nonexistent_tool")
        assert source == "other"
        assert source_name == ""

    def test_registered_plugin_tool(self):
        from tools.tool_search_catalog import _classify_source
        from tools.registry import registry
        def _h(args, **kw):
            return "{}"
        registry.register(
            name="test_classify_plugin_tool",
            handler=_h,
            schema=_td("test_classify_plugin_tool", "test"),
            toolset="testplugin",
        )
        source, source_name = _classify_source("test_classify_plugin_tool")
        assert source == "plugin"
        assert source_name == "testplugin"

    def test_registered_mcp_tool(self):
        from tools.tool_search_catalog import _classify_source
        from tools.registry import registry
        def _h(args, **kw):
            return "{}"
        registry.register(
            name="test_classify_mcp_tool",
            handler=_h,
            schema=_td("test_classify_mcp_tool", "test"),
            toolset="mcp-testserver",
        )
        source, source_name = _classify_source("test_classify_mcp_tool")
        assert source == "mcp"
        assert source_name == "mcp-testserver"


class TestSearchCatalogEdgeCases:
    def test_empty_catalog_returns_empty(self):
        from tools.tool_search_catalog import search_catalog
        assert search_catalog([], "query", limit=5) == []

    def test_limit_zero_returns_empty(self):
        from tools.tool_search_catalog import search_catalog
        from tools.tool_search_catalog import CatalogEntry, _tokenize, _entry_search_text
        d = _td("test_tool", "test description")
        e = CatalogEntry(name="test_tool", description="test", schema=d,
                         source="mcp", source_name="mcp-test")
        e._tokens = _tokenize(_entry_search_text(d))
        assert search_catalog([e], "test", limit=0) == []

    def test_empty_query_returns_empty(self):
        from tools.tool_search_catalog import search_catalog
        from tools.tool_search_catalog import CatalogEntry, _tokenize, _entry_search_text
        d = _td("test_tool", "test description")
        e = CatalogEntry(name="test_tool", description="test", schema=d,
                         source="mcp", source_name="mcp-test")
        e._tokens = _tokenize(_entry_search_text(d))
        assert search_catalog([e], "", limit=5) == []

    def test_whitespace_query_returns_empty(self):
        from tools.tool_search_catalog import search_catalog
        from tools.tool_search_catalog import CatalogEntry, _tokenize, _entry_search_text
        d = _td("test_tool", "test description")
        e = CatalogEntry(name="test_tool", description="test", schema=d,
                         source="mcp", source_name="mcp-test")
        e._tokens = _tokenize(_entry_search_text(d))
        assert search_catalog([e], "   ", limit=5) == []


class TestBridgeToolSchemas:
    def test_returns_three_schemas(self):
        from tools.tool_search import bridge_tool_schemas, BRIDGE_TOOL_NAMES
        schemas = bridge_tool_schemas(42)
        assert len(schemas) == 3
        names = {s["function"]["name"] for s in schemas}
        assert names == BRIDGE_TOOL_NAMES

    def test_search_schema_has_queries_param(self):
        from tools.tool_search import bridge_tool_schemas, TOOL_SEARCH_NAME
        schemas = bridge_tool_schemas(10)
        search_schema = next(s for s in schemas if s["function"]["name"] == TOOL_SEARCH_NAME)
        props = search_schema["function"]["parameters"]["properties"]
        assert "queries" in props
        assert "limit" in props

    def test_describe_schema_has_names_param(self):
        from tools.tool_search import bridge_tool_schemas, TOOL_DESCRIBE_NAME
        schemas = bridge_tool_schemas(10)
        desc_schema = next(s for s in schemas if s["function"]["name"] == TOOL_DESCRIBE_NAME)
        props = desc_schema["function"]["parameters"]["properties"]
        assert "names" in props

    def test_call_schema_has_calls_with_name_and_arguments(self):
        from tools.tool_search import bridge_tool_schemas, TOOL_CALL_NAME
        schemas = bridge_tool_schemas(10)
        call_schema = next(s for s in schemas if s["function"]["name"] == TOOL_CALL_NAME)
        props = call_schema["function"]["parameters"]["properties"]
        calls_item = props["calls"]["items"]
        assert "name" in calls_item["properties"]
        assert "arguments" in calls_item["properties"]

    def test_deferred_count_in_description(self):
        from tools.tool_search import bridge_tool_schemas, TOOL_SEARCH_NAME
        schemas = bridge_tool_schemas(99)
        search_schema = next(s for s in schemas if s["function"]["name"] == TOOL_SEARCH_NAME)
        assert "99" in search_schema["function"]["description"]


class TestIsBridgeTool:
    def test_bridge_names(self):
        from tools.tool_search import is_bridge_tool, BRIDGE_TOOL_NAMES
        for name in BRIDGE_TOOL_NAMES:
            assert is_bridge_tool(name)

    def test_non_bridge_name(self):
        from tools.tool_search import is_bridge_tool
        assert not is_bridge_tool("terminal")
        assert not is_bridge_tool("read_file")


class TestClassifyToolsBridgeFilter:
    def test_bridge_tools_filtered_from_classify(self):
        from tools.tool_search import classify_tools, TOOL_SEARCH_NAME
        defs = [_td("terminal", "core"), _td(TOOL_SEARCH_NAME, "bridge")]
        visible, deferrable = classify_tools(defs)
        names = {(td.get("function") or {}).get("name") for td in visible}
        assert TOOL_SEARCH_NAME not in names
        assert "terminal" in names
        assert deferrable == []


class TestEstimateTokensExceptionPath:
    def test_non_serializable_falls_back_to_str(self):
        from tools.tool_search import estimate_tokens_from_schemas
        # A dict with a non-JSON-serializable value triggers the fallback.
        defs = [{"function": {"name": "bad", "description": object()}}]
        tokens = estimate_tokens_from_schemas(defs)
        assert tokens > 0


class TestBuildCatalogEdgeCases:
    def test_skips_tool_without_name(self):
        from tools.tool_search import build_catalog
        defs = [_td("", "no name")]
        catalog = build_catalog(defs)
        assert catalog == []

    def test_builds_entry_with_tokens(self):
        from tools.tool_search import build_catalog
        defs = [_td("test_catalog_tool", "a test tool description")]
        catalog = build_catalog(defs)
        assert len(catalog) == 1
        assert catalog[0].name == "test_catalog_tool"
        assert len(catalog[0]._tokens) > 0


class TestSharedToolRecord:
    def test_caps_description_at_500(self):
        from tools.tool_search import _shared_tool_record, CatalogEntry
        long_desc = "x" * 600
        e = CatalogEntry(
            name="test", description=long_desc,
            schema={}, source="mcp", source_name="mcp-test",
        )
        record = _shared_tool_record(e)
        assert len(record["description"]) <= 501
        assert record["description"].endswith("…")

    def test_none_description_becomes_empty(self):
        from tools.tool_search import _shared_tool_record, CatalogEntry
        e = CatalogEntry(
            name="test", description="",
            schema={}, source="mcp", source_name="mcp-test",
        )
        record = _shared_tool_record(e)
        assert record["description"] == ""


class TestDispatchToolSearchWithResults:
    def test_search_with_limit(self):
        from tools.tool_search import dispatch_tool_search, ToolSearchConfig
        from tools.registry import registry
        for i in range(3):
            def _h(args, **kw):
                return json.dumps({"ok": True})
            registry.register(
                name=f"test_search_limit_{i}",
                handler=_h,
                schema=_td(f"test_search_limit_{i}", f"test tool {i}"),
                toolset="mcp-searchtest",
            )
        defs = [_td(f"test_search_limit_{i}", f"test tool {i}") for i in range(3)]
        result = dispatch_tool_search(
            {"queries": ["test"], "limit": 2},
            current_tool_defs=defs,
            config=ToolSearchConfig.from_raw({"enabled": "on"}),
        )
        parsed = json.loads(result)
        assert "results" in parsed
        assert len(parsed["results"]) == 1
        assert len(parsed["results"][0]["matches"]) <= 2

    def test_search_default_limit_when_none(self):
        from tools.tool_search import dispatch_tool_search, ToolSearchConfig
        cfg = ToolSearchConfig.from_raw({"enabled": "on", "search_default_limit": 3})
        result = dispatch_tool_search(
            {"queries": ["test"]},
            current_tool_defs=[],
            config=cfg,
        )
        parsed = json.loads(result)
        assert "total_available" in parsed


class TestDispatchToolDescribeSuccess:
    def test_describe_finds_tool(self):
        from tools.tool_search import dispatch_tool_describe
        from tools.registry import registry
        def _h(args, **kw):
            return "{}"
        registry.register(
            name="test_describe_success_tool",
            handler=_h,
            schema=_td("test_describe_success_tool", "a described tool",
                       {"param": {"type": "string"}}),
            toolset="mcp-describetest",
        )
        defs = [_td("test_describe_success_tool", "a described tool",
                    {"param": {"type": "string"}})]
        result = dispatch_tool_describe(
            {"names": ["test_describe_success_tool"]},
            current_tool_defs=defs,
        )
        parsed = json.loads(result)
        assert "tools" in parsed
        assert "test_describe_success_tool" in parsed["tools"]
        tool = parsed["tools"]["test_describe_success_tool"]
        assert "param" in tool["parameters"]["properties"]

    def test_describe_tool_not_in_current_defs(self):
        from tools.tool_search import dispatch_tool_describe
        from tools.registry import registry
        def _h(args, **kw):
            return "{}"
        registry.register(
            name="test_describe_missing_tool",
            handler=_h,
            schema=_td("test_describe_missing_tool", "desc"),
            toolset="mcp-describetest2",
        )
        result = dispatch_tool_describe(
            {"names": ["test_describe_missing_tool"]},
            current_tool_defs=[],
        )
        parsed = json.loads(result)
        assert "not_found" in parsed
        assert "test_describe_missing_tool" in parsed["not_found"]


class TestResolveUnderlyingCallEdgeCases:
    def test_missing_name(self):
        from tools.tool_search import resolve_underlying_call
        name, args, err = resolve_underlying_call({})
        assert name is None
        assert err is not None
        assert "name" in err

    def test_empty_name(self):
        from tools.tool_search import resolve_underlying_call
        name, args, err = resolve_underlying_call({"name": ""})
        assert name is None
        assert err is not None
        assert "name" in err

    def test_missing_arguments_defaults_to_empty(self):
        from tools.tool_search import resolve_underlying_call
        name, args, err = resolve_underlying_call({"name": "fake_tool"})
        # err will be about classification, but arguments should be {}
        assert args == {}

    def test_non_dict_arguments(self):
        from tools.tool_search import resolve_underlying_call
        name, args, err = resolve_underlying_call({
            "name": "fake_tool",
            "arguments": [1, 2, 3],
        })
        assert name is None
        assert err is not None
        assert "object" in err


class TestAssembleToolDefsActivation:
    def test_activation_with_deferrable_tools(self):
        from tools.tool_search import (
            assemble_tool_defs, ToolSearchConfig, BRIDGE_TOOL_NAMES,
        )
        from tools.registry import registry
        for i in range(5):
            def _h(args, **kw):
                return "{}"
            registry.register(
                name=f"test_assemble_act_{i}",
                handler=_h,
                schema=_td(f"test_assemble_act_{i}", f"tool {i} " * 100,
                           {"q": {"type": "string", "description": "x" * 200}}),
                toolset="mcp-assembletest",
            )
        defs = [_td(f"test_assemble_act_{i}", f"tool {i} " * 100,
                    {"q": {"type": "string", "description": "x" * 200}})
                for i in range(5)]
        result = assemble_tool_defs(
            defs,
            context_length=200_000,
            config=ToolSearchConfig.from_raw({"enabled": "on"}),
        )
        assert result.activated is True
        assert result.deferred_count == 5
        names = {(t.get("function") or {}).get("name") for t in result.tool_defs}
        assert BRIDGE_TOOL_NAMES.issubset(names)

    def test_threshold_tokens_reports_listing_budget_when_activated(self):
        from tools.tool_search import assemble_tool_defs, ToolSearchConfig
        from tools.registry import registry
        def _h(args, **kw):
            return "{}"
        registry.register(
            name="test_threshold_tool",
            handler=_h,
            schema=_td("test_threshold_tool", "small"),
            toolset="mcp-thresholdtest",
        )
        defs = [_td("test_threshold_tool", "small")]
        result = assemble_tool_defs(
            defs,
            context_length=200_000,
            config=ToolSearchConfig.from_raw({"enabled": "auto", "threshold_pct": 10}),
        )
        assert result.activated
        assert result.deferred_count == 1
        # Effective budget = min(threshold_pct% of context, listing_max_tokens).
        # 10% of 200_000 = 20_000, but listing_max_tokens defaults to 4000.
        assert result.threshold_tokens == 4_000
        assert result.tier == 1


class TestTokenizeEdgeCases:
    def test_empty_string(self):
        from tools.tool_search_catalog import _tokenize
        assert _tokenize("") == []

    def test_none_input(self):
        from tools.tool_search_catalog import _tokenize
        assert _tokenize(None) == []  # type: ignore[arg-type]

    def test_only_non_alphanumeric(self):
        from tools.tool_search_catalog import _tokenize
        assert _tokenize("---...___") == []

    def test_mixed_case_lowercased(self):
        from tools.tool_search_catalog import _tokenize
        tokens = _tokenize("Hello WORLD")
        assert tokens == ["hello", "world"]


class TestEntrySearchText:
    def test_includes_name_words(self):
        from tools.tool_search_catalog import _entry_search_text
        text = _entry_search_text(_td("my_cool_tool", "desc"))
        assert "my" in text
        assert "cool" in text
        assert "tool" in text

    def test_includes_param_names(self):
        from tools.tool_search_catalog import _entry_search_text
        text = _entry_search_text(_td("test", "desc", {"query": {"type": "string"}}))
        assert "query" in text

    def test_empty_function(self):
        from tools.tool_search_catalog import _entry_search_text
        text = _entry_search_text({})
        assert text.strip() == ""
