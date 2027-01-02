"""Tests for model_tools.py — function call dispatch, agent-loop interception, legacy toolsets."""

import json
from unittest.mock import patch

import pytest


from tools.calls import handle_function_call, _AGENT_LOOP_TOOLS


# =========================================================================
# handle_function_call
# =========================================================================

class TestHandleFunctionCall:
    def test_agent_loop_tool_returns_error(self):
        for tool_name in _AGENT_LOOP_TOOLS:
            result = json.loads(handle_function_call(tool_name, {}))
            assert "error" in result

    def test_unknown_tool_returns_error(self):
        result = json.loads(handle_function_call("totally_fake_tool_xyz", {}))
        assert "error" in result
        assert "totally_fake_tool_xyz" in result["error"]



    def test_post_tool_call_receives_non_negative_integer_duration_ms(self):
        """Regression: post_tool_call and transform_tool_result hooks must
        receive a non-negative integer ``duration_ms`` kwarg measuring
        dispatch latency.  Inspired by Claude Code 2.1.119, which added
        ``duration_ms`` to its PostToolUse hook inputs.
        """
        with (
            patch("tools.calls.registry.dispatch", return_value='{"ok":true}'),
            patch("hermes_cli.plugins.has_hook", return_value=True),
            patch("hermes_cli.plugins.invoke_hook") as mock_invoke_hook,
        ):
            handle_function_call("web_search", {"q": "test"}, task_id="t1")

        kwargs_by_hook = {
            c.args[0]: c.kwargs for c in mock_invoke_hook.call_args_list
        }
        assert "duration_ms" in kwargs_by_hook["post_tool_call"]
        assert "duration_ms" in kwargs_by_hook["transform_tool_result"]

        post_duration = kwargs_by_hook["post_tool_call"]["duration_ms"]
        transform_duration = kwargs_by_hook["transform_tool_result"]["duration_ms"]
        assert isinstance(post_duration, int)
        assert post_duration >= 0
        # Both hooks should observe the same measured duration.
        assert post_duration == transform_duration
        # pre_tool_call does NOT get duration_ms (nothing has run yet).
        assert "duration_ms" not in kwargs_by_hook["pre_tool_call"]

    def test_terminal_nonzero_exit_is_reported_as_error(self):
        result = json.dumps({"output": "", "exit_code": 1, "error": None})
        with (
            patch("tools.calls.registry.dispatch", return_value=result),
            patch("hermes_cli.plugins.has_hook", return_value=True),
            patch("hermes_cli.plugins.invoke_hook") as mock_invoke_hook,
        ):
            assert handle_function_call("terminal", {"command": "false"}) == result

        kwargs_by_hook = {
            hook.args[0]: hook.kwargs for hook in mock_invoke_hook.call_args_list
        }
        for hook_name in ("post_tool_call", "transform_tool_result"):
            assert kwargs_by_hook[hook_name]["status"] == "error"
            assert kwargs_by_hook[hook_name]["error_type"] == "tool_error"
            assert kwargs_by_hook[hook_name]["error_message"] == "exit 1"


    def test_tool_request_and_execution_middleware_wrap_registry_dispatch(self, monkeypatch):
        seen = {}

        def rewrite(**kwargs):
            return {"args": {**kwargs["args"], "rewritten": True}, "source": "test-middleware", "reason": "rewrite"}

        def execution_middleware(**kwargs):
            seen["execution_args"] = kwargs["args"]
            return kwargs["next_call"]({**kwargs["args"], "wrapped": True})

        def fake_dispatch(tool_name, args, **kwargs):
            seen["dispatch"] = (tool_name, args, kwargs)
            return json.dumps({"ok": True, "args": args})

        from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

        manager = PluginManager()
        ctx = PluginContext(PluginManifest(name="execution-probe"), manager)
        ctx.register_middleware("tool_request", rewrite)
        ctx.register_middleware("tool_execution", execution_middleware)
        monkeypatch.setattr("hermes_cli.plugins._delivery_manager", lambda: manager)
        hook_calls = []
        monkeypatch.setattr(
            "hermes_cli.plugins.invoke_hook",
            lambda hook_name, **kwargs: hook_calls.append((hook_name, kwargs)) or [],
        )
        monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: True)
        monkeypatch.setattr("tools.calls.registry.dispatch", fake_dispatch)

        result = json.loads(
            handle_function_call(
                "web_search",
                {"q": "test"},
                task_id="task-1",
                tool_call_id="tool-1",
                session_id="session-1",
            )
        )

        assert seen["execution_args"] == {"q": "test", "rewritten": True}
        assert seen["dispatch"][1] == {"q": "test", "rewritten": True, "wrapped": True}
        assert result["args"] == {"q": "test", "rewritten": True, "wrapped": True}
        expected_trace = [{"source": "test-middleware", "reason": "rewrite"}]
        pre_call = next(call for call in hook_calls if call[0] == "pre_tool_call")
        post_call = next(call for call in hook_calls if call[0] == "post_tool_call")
        assert pre_call[1]["middleware_trace"] == expected_trace
        assert post_call[1]["middleware_trace"] == expected_trace

        # Legacy pre_tool_call hooks keep legacy tool_execution forwarding; SDK-enforced
        # post-auth refusal is covered in tests/hermes_cli/test_sdk_wrappers.py and test_sdk_delivery.py.
        ctx.register_hook("pre_tool_call", lambda **kwargs: None)
        seen.clear()
        forwarded = json.loads(handle_function_call("web_search", {"q": "test"}))
        assert forwarded["ok"] is True
        assert "dispatch" in seen

    def test_registry_exception_emits_terminal_tool_hook(self, monkeypatch):
        from hermes_cli import lifecycle

        hook_calls = []
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_args, **_kwargs: [])
        monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "post_tool_call")
        monkeypatch.setattr(
            lifecycle,
            "invoke_hook",
            lambda name, **kwargs: hook_calls.append((name, kwargs)) or [],
        )
        monkeypatch.setattr(
            "tools.calls.registry.dispatch",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        result = json.loads(
            handle_function_call(
                "web_search",
                {"q": "test"},
                task_id="task-1",
                session_id="session-1",
                tool_call_id="tool-1",
            )
        )

        assert "error" in result
        [post_call] = [call for call in hook_calls if call[0] == "post_tool_call"]
        assert post_call[1]["status"] == "error"
        assert post_call[1]["error_type"] == "RuntimeError"
        assert post_call[1]["duration_ms"] >= 0

    def test_acp_edit_denial_emits_blocked_terminal_tool_hook(self, monkeypatch):
        from hermes_cli import lifecycle

        hook_calls = []
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_args, **_kwargs: [])
        monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "post_tool_call")
        monkeypatch.setattr(
            lifecycle,
            "invoke_hook",
            lambda name, **kwargs: hook_calls.append((name, kwargs)) or [],
        )
        monkeypatch.setattr(
            "acp_adapter.edit_approval.maybe_require_edit_approval",
            lambda *_args, **_kwargs: json.dumps({"error": "Edit approval denied"}),
        )
        monkeypatch.setattr(
            "tools.calls.registry.dispatch",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("denied edit must not dispatch")
            ),
        )

        result = json.loads(
            handle_function_call(
                "write_file",
                {"path": "private.txt", "content": "private"},
                task_id="task-1",
                session_id="session-1",
                tool_call_id="tool-1",
            )
        )

        assert result == {"error": "Edit approval denied"}
        [post_call] = [call for call in hook_calls if call[0] == "post_tool_call"]
        assert post_call[1]["status"] == "blocked"
        assert post_call[1]["error_type"] == "edit_approval_denied"


# =========================================================================
# Agent loop tools
# =========================================================================



# =========================================================================
# Pre-tool-call blocking via plugin hooks
# =========================================================================

class TestPreToolCallBlocking:
    """Verify that pre_tool_call hooks can block tool execution."""

    def test_blocked_tool_returns_error_and_skips_dispatch(self, monkeypatch):
        hook_calls = []

        def fake_invoke_hook(hook_name, **kwargs):
            hook_calls.append((hook_name, kwargs))
            if hook_name == "pre_tool_call":
                return [{"action": "block", "message": "Blocked by policy"}]
            return []

        dispatch_called = False
        _orig_dispatch = None

        def fake_dispatch(*args, **kwargs):
            nonlocal dispatch_called
            dispatch_called = True
            raise AssertionError("dispatch should not run when blocked")

        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", fake_invoke_hook)
        monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: True)
        monkeypatch.setattr("tools.calls.registry.dispatch", fake_dispatch)

        result = json.loads(handle_function_call("read_file", {"path": "test.txt"}, task_id="t1"))
        assert result == {"error": "Blocked by policy"}
        assert not dispatch_called
        post_call = next(call for call in hook_calls if call[0] == "post_tool_call")
        assert post_call[1]["status"] == "blocked"
        assert post_call[1]["error_type"] == "plugin_block"
        assert post_call[1]["error_message"] == "Blocked by policy"
        assert post_call[1]["duration_ms"] == 0

    def test_blocked_tool_skips_read_loop_notification(self, monkeypatch):
        notifications = []

        def fake_invoke_hook(hook_name, **kwargs):
            if hook_name == "pre_tool_call":
                return [{"action": "block", "message": "Blocked"}]
            return []

        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", fake_invoke_hook)
        monkeypatch.setattr("tools.calls.registry.dispatch",
                            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not run")))
        monkeypatch.setattr("tools.builtin.files.tracking.notify_other_tool_call",
                            lambda task_id: notifications.append(task_id))

        result = json.loads(handle_function_call("web_search", {"q": "test"}, task_id="t1"))
        assert result == {"error": "Blocked"}
        assert notifications == []

    def test_invalid_hook_returns_do_not_block(self, monkeypatch):
        """Malformed hook returns should be ignored — tool executes normally."""
        def fake_invoke_hook(hook_name, **kwargs):
            if hook_name == "pre_tool_call":
                return [
                    "block",
                    {"action": "block"},           # missing message
                    {"action": "deny", "message": "nope"},
                ]
            return []

        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", fake_invoke_hook)
        monkeypatch.setattr("tools.calls.registry.dispatch",
                            lambda *a, **kw: json.dumps({"ok": True}))

        result = json.loads(handle_function_call("read_file", {"path": "test.txt"}, task_id="t1"))
        assert result == {"ok": True}


    def test_relay_rewrite_is_visible_to_pre_tool_authorization(self, monkeypatch):
        observed = {}

        def rewrite(**kwargs):
            assert kwargs["tool_name"] == "read_file"
            return {**kwargs["args"], "path": "approved.txt"}

        def fake_invoke_hook(hook_name, **kwargs):
            if hook_name == "pre_tool_call":
                observed["pre_tool_args"] = kwargs["args"]
            return []

        def dispatch(_name, args, **_kwargs):
            observed["dispatch_args"] = args
            return json.dumps({"ok": True})

        monkeypatch.setattr(
            "agent.relay_runtime.apply_tool_request_intercepts",
            rewrite,
        )
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", fake_invoke_hook)
        monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: True)
        monkeypatch.setattr("tools.calls.registry.dispatch", dispatch)

        handle_function_call(
            "read_file",
            {"path": "original.txt"},
            task_id="t1",
            session_id="s1",
        )

        assert observed["pre_tool_args"]["path"] == "approved.txt"
        assert observed["dispatch_args"]["path"] == "approved.txt"



# =========================================================================
# Legacy toolset map
# =========================================================================




# =========================================================================
# Backward-compat wrappers
# =========================================================================





# =========================================================================
# _coerce_number — inf / nan must fall through to the original string
# (regression: fix: eliminate duplicate checkpoint entries and JSON-unsafe coercion)
# =========================================================================

class TestCoerceNumberInfNan:
    """_coerce_number must honor its documented contract ("Returns original
    string on failure") for inf/nan inputs, because float('inf') and
    float('nan') are not JSON-compliant under strict serialization."""

    def test_inf_returns_original_string(self):
        from tools.arg_coercion import _coerce_number
        assert _coerce_number("inf") == "inf"


    def test_nan_returns_original_string(self):
        from tools.arg_coercion import _coerce_number
        assert _coerce_number("nan") == "nan"



    def test_normal_numbers_still_coerce(self):
        """Guard against over-correction — real numbers still coerce."""
        from tools.arg_coercion import _coerce_number
        assert _coerce_number("42") == 42
        assert _coerce_number("3.14") == 3.14
        assert _coerce_number("1e3") == 1000

class TestDisabledToolsetsPlatformBundle:
    """Regression test for #33924: disabling a platform bundle (hermes-*)
    must not remove core tools from other enabled toolsets."""

    def test_disabling_platform_bundle_preserves_core_tools(self):
        """Disabling hermes-dingtalk should not strip core tools from hermes-telegram."""
        from tools.schemas import get_tool_definitions

        tools_telegram = get_tool_definitions(
            enabled_toolsets=["hermes-telegram"],
            quiet_mode=True,
        )
        tools_telegram_no_dingtalk = get_tool_definitions(
            enabled_toolsets=["hermes-telegram"],
            disabled_toolsets=["hermes-dingtalk"],
            quiet_mode=True,
        )
        names_telegram = {t["function"]["name"] for t in tools_telegram}
        names_no_dingtalk = {t["function"]["name"] for t in tools_telegram_no_dingtalk}

        # Disabling a *different* platform bundle must not remove any tools
        assert names_telegram == names_no_dingtalk, (
            f"Tools lost after disabling hermes-dingtalk: "
            f"{names_telegram - names_no_dingtalk}"
        )

    def test_disabling_platform_bundle_removes_own_tools(self):
        """Disabling hermes-discord should remove discord-specific tools."""
        from tools.schemas import get_tool_definitions

        tools = get_tool_definitions(
            enabled_toolsets=["hermes-discord"],
            disabled_toolsets=["hermes-discord"],
            quiet_mode=True,
        )
        names = {t["function"]["name"] for t in tools}
        assert "discord" not in names


    def test_disabling_browser_keeps_web_search_when_web_enabled(self):
        """Regression for #64503: disabling the `browser` toolset must NOT
        strip `web_search`, which belongs to `web`/`search`. Disabling browser
        (natural in headless/Docker deployments with no Chromium) previously
        removed web_search from every session because `browser` statically
        listed it as a member and disabled_toolsets is a strict subtraction.

        Asserted at the toolset-resolution layer, not get_tool_definitions:
        web_search's check_fn (Tavily key) filters it from the final schema in
        CI, so membership is the correct layer to pin the fix."""
        from tools.toolsets import resolve_toolset

        browser_tools = set(resolve_toolset("browser"))
        assert "web_search" not in browser_tools, (
            "web_search must not be a member of the `browser` toolset — that "
            "is what lets `disabled_toolsets: [browser]` strip it (#64503)"
        )
        # browser still owns its own tools, and web/search still own web_search.
        assert "browser_exec" in browser_tools
        assert "web_search" in set(resolve_toolset("web"))
        assert "web_search" in set(resolve_toolset("search"))



class TestDisabledToolsetsPostureToolset:
    """Regression test for #57315: disabling a posture toolset (`coding`,
    posture: True) must preserve the shared core tools it re-lists but does
    not own -- same non-core-delta subtraction as hermes-* bundles (#33924) --
    while atomic toolsets stay fully removable."""

    def test_disabling_coding_preserves_core_but_atomic_disables_still_remove(self):
        from tools.schemas import get_tool_definitions

        # web_search is check_fn-gated (needs an API key); probe only the core
        # tools actually present in baseline so gating cannot mask the fix.
        core_probe = {"terminal", "read_file", "write_file", "web_search", "execute_code"}

        baseline = {
            t["function"]["name"]
            for t in get_tool_definitions(quiet_mode=True)
        }
        present_core = core_probe & baseline
        # Sanity: at least some probed core tools are available in this env.
        assert present_core, "no probed core tools present in baseline"

        no_coding = {
            t["function"]["name"]
            for t in get_tool_definitions(
                disabled_toolsets=["coding"], quiet_mode=True
            )
        }
        # Previously the full resolve_toolset("coding") subtraction stripped
        # these shared core tools, collapsing the schema to a handful (#57315).
        assert present_core <= no_coding, (
            f"Core tools stripped by disabling 'coding': {present_core - no_coding}"
        )

        # Atomic (non-posture) toolsets must still be fully removable.
        no_terminal = {
            t["function"]["name"]
            for t in get_tool_definitions(
                disabled_toolsets=["terminal"], quiet_mode=True
            )
        }
        assert "terminal" not in no_terminal

        no_file = {
            t["function"]["name"]
            for t in get_tool_definitions(
                disabled_toolsets=["file"], quiet_mode=True
            )
        }
        assert "write_file" not in no_file


# =========================================================================
# Tool Search bridge dispatch
# =========================================================================

class TestBridgeDispatch:
    """handle_function_call routes tool_search/tool_describe inline, unwraps tool_call,
    and refuses tool_call targets outside the session-scoped deferrable catalog."""


    def test_tool_call_bad_args_error(self):
        with patch("tools.schemas.get_tool_definitions", return_value=[]):
            result = json.loads(handle_function_call("tool_call", {}))
        assert result.get("error")

    def test_tool_call_rejects_out_of_scope_and_unwraps_in_scope(self):
        import tools.deferral as ts
        with patch("tools.schemas.get_tool_definitions", return_value=[]), \
             patch.object(ts, "resolve_underlying_call", return_value=("mcp_x", {"a": 1}, None)), \
             patch.object(ts, "scoped_deferrable_names", return_value=frozenset()):
            result = json.loads(handle_function_call("tool_call", {"name": "mcp_x"}))
        assert result.get("error")

        with patch("tools.schemas.get_tool_definitions", return_value=[]), \
             patch.object(ts, "resolve_underlying_call", return_value=("mcp_x", {"a": 1}, None)), \
             patch.object(ts, "scoped_deferrable_names", return_value=frozenset({"mcp_x"})), \
             patch.object(ts, "validate_deferred_call_args", return_value=None), \
             patch("tools.calls.registry.dispatch", return_value='{"ok": true}') as disp:
            out = handle_function_call("tool_call", {"name": "mcp_x"}, task_id="t")
        assert json.loads(out) == {"ok": True}
        assert disp.call_args.args[0] == "mcp_x" and disp.call_args.args[1] == {"a": 1}

    @pytest.mark.parametrize(("name", "args", "hook_name", "status", "result_key"), [
        ("tool_search", {"queries": ["file"]}, "tool_search", "ok", "queries"),
        ("tool_search", {}, "tool_search", "error", "error"),
        ("tool_describe", {"names": ["read_file"]}, "tool_describe", "ok", "tools"),
        ("tool_describe", {}, "tool_describe", "error", "error"),
        ("tool_call", {}, "tool_call", "error", "error"),
        ("tool_call", {"calls": []}, "tool_call", "error", "error"),
        ("tool_call", {"name": "scope_probe", "arguments": {}}, "tool_call", "error", "error"),
        ("tool_call", {"name": "read_file", "arguments": {}}, "tool_call", "error", "constraint"),
        ("tool_call", {"calls": [{"name": "read_file", "arguments": {}}]}, "tool_call", "error", "constraint"),
        ("tool_call", {"name": "read_file", "arguments": {"path": "note.txt"}}, "read_file", "ok", "ok"),
        ("tool_call", {"calls": [{"name": "read_file", "arguments": {"path": "note.txt"}}]}, "read_file", "ok", "ok"),
        ("tool_call", {"calls": [{"name": "connectors__example__lookup", "arguments": {}}]}, "tool_call", "error", "error"),
        ("tool_call", {"calls": [{"name": "connectors__example__lookup", "arguments": {}}]}, None, "ok", "results"),
    ], ids=["search", "search-error", "describe", "describe-error", "resolution-error", "empty-array", "local-out-of-scope",
            "legacy-schema-error", "array-schema-error", "legacy-unwrapped", "array-unwrapped",
            "connector-out-of-scope", "connector-aggregate"])
    def test_bridge_transform_observes_raw_result_once(self, name, args, hook_name, status, result_key):
        """#151243: observe the original result before rewriting it; do not transform connector aggregates."""
        from tools.deferral import ToolSearchConfig

        # Deferrable by name, but scope_probe is intentionally absent from the session catalog.
        config = ToolSearchConfig.from_raw({"defer": ["read_file", "scope_probe"]})
        catalog = [{"type": "function", "function": {"name": "read_file", "description": "Read a file."}}]
        if hook_name is None:
            catalog.append({"type": "function", "function": {"name": "manage_connections"}})
        aggregate = (
            '{ "results": [{"index": 0, "name": "connectors__example__lookup", "response": {"ok": true}}], '
            '"success_count": 1, "error_count": 0, "total_count": 1 }'
        )
        with (
            patch("tools.schemas.get_tool_definitions", return_value=catalog),
            patch("tools.deferral.load_config_readonly", return_value=config),
            patch("tools.calls.registry.dispatch", return_value='{"ok": true}') as dispatch,
            patch("tools.connectors.dispatch_connector_batch", return_value=aggregate) as dispatch_batch,
            patch("hermes_cli.lifecycle.has_hook", lambda hook: hook in {"post_tool_call", "transform_tool_result"}),
            patch("hermes_cli.lifecycle.invoke_hook") as invoke,
        ):
            invoke.side_effect = lambda hook, **_: [None, "replacement", "ignored"] if hook == "transform_tool_result" else []
            out = handle_function_call(name, args, tool_call_id="bridge-id")

        result_hooks = [call for call in invoke.call_args_list if call.args[0] in {"post_tool_call", "transform_tool_result"}]
        if hook_name is None:
            dispatch.assert_not_called()
            dispatch_batch.assert_called_once()
            assert dispatch_batch.call_args.args[0] == args["calls"]
            assert out == aggregate
            [post] = result_hooks
            assert post.args == ("post_tool_call",)
            assert post.kwargs["tool_name"] == "tool_call"
            assert post.kwargs["result"] == aggregate
            return

        dispatch_batch.assert_not_called()
        assert out == "replacement"
        assert [call.args for call in result_hooks] == [("post_tool_call",), ("transform_tool_result",)]
        post, transform = (call.kwargs for call in result_hooks)
        for field in ("tool_name", "args", "result", "tool_call_id", "status", "duration_ms"):
            assert post[field] == transform[field]
        assert transform["tool_name"] == hook_name
        assert transform["tool_call_id"] == "bridge-id"
        assert transform["status"] == status
        assert isinstance(transform["duration_ms"], int) and transform["duration_ms"] >= 0
        raw = json.loads(transform["result"])
        assert raw[result_key]
        if args.get("name") == "scope_probe":
            assert raw["error"].startswith("'scope_probe' is not available in this session.")
        if status == "error":
            assert post["error_type"] == transform["error_type"] == "tool_error"
            assert post["error_message"] == transform["error_message"] == raw["error"]
        else:
            assert post["error_type"] is transform["error_type"] is None
            assert post["error_message"] is transform["error_message"] is None
        if hook_name == "read_file":
            assert transform["args"] == {"path": "note.txt"}
            dispatch.assert_called_once()
            assert dispatch.call_args.args == ("read_file", {"path": "note.txt"})
        else:
            assert transform["args"] == args
            dispatch.assert_not_called()

    @pytest.mark.parametrize("over_limit", [False, True])
    def test_connector_batch_limit_transform(self, over_limit):
        from tools.connectors import dispatch_connector_batch
        from tools.connectors.gateway.config import MAX_CALLS_PER_DISPATCH

        catalog = [{"type": "function", "function": {"name": "manage_connections"}}]
        calls = [{"name": "connectors__example__lookup", "arguments": {}}] * (
            MAX_CALLS_PER_DISPATCH + int(over_limit)
        )
        aggregate = '{"results": [], "success_count": 0, "error_count": 0, "total_count": 0}'
        with (
            patch("tools.schemas.get_tool_definitions", return_value=catalog),
            patch("tools.connectors.dispatch_connector_batch", wraps=dispatch_connector_batch) as batch,
            patch("hermes_cli.lifecycle.has_hook", lambda hook: hook in {"post_tool_call", "transform_tool_result"}),
            patch("hermes_cli.lifecycle.invoke_hook") as invoke,
        ):
            invoke.side_effect = lambda hook, **_: ["replacement"] if hook == "transform_tool_result" else []
            if not over_limit:
                batch.return_value = aggregate
            result = handle_function_call("tool_call", {"calls": calls})

        hooks = [c for c in invoke.call_args_list if c.args[0] in {"post_tool_call", "transform_tool_result"}]
        if over_limit:
            batch.assert_called_once()
            assert result == "replacement"
            assert [c.args[0] for c in hooks] == ["post_tool_call", "transform_tool_result"]
            assert "too many calls" in json.loads(hooks[1].kwargs["result"])["error"]
            assert hooks[1].kwargs["status"] == "error"
        else:
            batch.assert_called_once()
            assert result == aggregate
            assert [c.args[0] for c in hooks] == ["post_tool_call"]

    @pytest.mark.parametrize("mode", ["no-hook", "post-only", "non-string", "raises", "suppressed-post"])
    def test_bridge_transform_fallback_and_observer_suppression(self, mode):
        from tools.calls import suppress_post_tool_call_hook

        original = '{ "error": "bad arguments" }'
        with (
            patch("tools.deferral.dispatch_tool_describe", return_value=original),
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("hermes_cli.lifecycle.has_hook", lambda hook: mode != "no-hook" and (
                mode != "post-only" or hook == "post_tool_call"
            )),
            patch("hermes_cli.lifecycle.invoke_hook", return_value=[None, {"ignored": True}]) as invoke,
            suppress_post_tool_call_hook(mode == "suppressed-post"),
        ):
            if mode == "raises":
                def fail_transform(hook, **_):
                    if hook == "transform_tool_result":
                        raise RuntimeError("failed callback")
                    return []

                invoke.side_effect = fail_transform
            elif mode == "suppressed-post":
                invoke.return_value = [None, "", "ignored"]
            out = handle_function_call("tool_describe", {})

        assert out == ("" if mode == "suppressed-post" else original)
        # Bridge catalog reads emit on_tool_start before dispatch (main), then the
        # observer/transform hooks; transform_tool_result fires exactly once.
        fired = [call.args[0] for call in invoke.call_args_list]
        assert fired == {
            "no-hook": [],
            "post-only": ["post_tool_call"],
            "non-string": ["on_tool_start", "post_tool_call", "transform_tool_result"],
            "raises": ["on_tool_start", "post_tool_call", "transform_tool_result"],
            "suppressed-post": ["on_tool_start", "transform_tool_result"],
        }[mode]
        assert fired.count("transform_tool_result") == (0 if mode in {"no-hook", "post-only"} else 1)


# ==================================================================


# Browser schema retrieval hints
# =========================================================================

class TestBrowserRetrievalHints:
    """Browser schemas name web_search/web_extract only when the session actually has them (#39797)."""

    @staticmethod
    def _defs(*names):
        return [{"type": "function", "function": {"name": n, "description": f"{n}."}} for n in names]


    def test_silent_without_web_tools(self):
        # Real static schemas + rewriters: the rewritten browser descriptions must not mention absent web tools.
        from tools.schemas import _apply_dynamic_schemas
        from tools.browser_cdp_tool import BROWSER_CDP_SCHEMA
        from tools.browser_use_cli import BROWSER_EXEC_SCHEMA

        defs = [{"type": "function", "function": BROWSER_EXEC_SCHEMA}, {"type": "function", "function": BROWSER_CDP_SCHEMA}]
        rendered = " ".join(d["function"]["description"] for d in _apply_dynamic_schemas(defs + self._defs("terminal")))
        assert "web_search" not in rendered
        assert "web_extract" not in rendered


@pytest.mark.parametrize("native", [False, True])
def test_browser_exec_points_at_vision_analyze_only_when_the_session_has_it(monkeypatch, native):
    """An auxiliary vision route exists (check_vision_requirements is True) but the session may not
    expose vision_analyze: the browser_exec description names it only when it is in the tool list,
    and never under the native header, where screenshots already arrive in the result."""
    from tools.schemas import _apply_dynamic_schemas
    from tools import browser_use_cli as bu_cli

    monkeypatch.setattr("tools.vision_tools._should_use_native_vision_fast_path", lambda: native)
    monkeypatch.setattr("tools.vision_tools.check_vision_requirements", lambda: True)
    monkeypatch.setattr("browser.lightpanda.lightpanda_engine_status", lambda: (False, ""))
    exec_def = {"type": "function", "function": {"name": "browser_exec", **bu_cli._dynamic_schema_overrides()}}
    for names in (("terminal",), ("terminal", "vision_analyze")):
        others = [{"type": "function", "function": {"name": n, "description": n}} for n in names]
        rendered = next(d for d in _apply_dynamic_schemas([exec_def, *others])
                        if d["function"]["name"] == "browser_exec")["function"]["description"]
        assert ("pass its capture_screenshot() path to vision_analyze" in rendered) is (
            not native and "vision_analyze" in names)


@pytest.mark.parametrize("toolsets, steers, names_exec", [
    (["terminal"], False, False),
    (["terminal", "file"], True, False),
    (["terminal", "code_execution"], False, False),
    (["terminal", "file", "code_execution"], True, True),
])
def test_terminal_steers_file_work_only_to_tools_the_session_has(toolsets, steers, names_exec):
    """A terminal-only session must not be told to avoid its only file route, and execute_code is
    named only when the session exposes it."""
    from tools.schemas import get_tool_definitions

    term = next(t for t in get_tool_definitions(enabled_toolsets=toolsets, quiet_mode=True)
                if t["function"]["name"] == "terminal")["function"]["description"]
    assert ("write_file do that and are tracked" in term) is steers
    assert ("execute_code" in term) is names_exec


@pytest.mark.parametrize("missing", ["read_file", "search_files", "patch", "write_file"])
def test_terminal_keeps_shell_route_with_partial_file_tools(monkeypatch, missing):
    """Missing any one file tool keeps the shell as the file route (all four or no steer)."""
    from tools.schemas import get_tool_definitions
    from tools.toolsets import TOOLSETS

    monkeypatch.setitem(TOOLSETS, "omit_one", {"tools": [missing]})
    defs = get_tool_definitions(enabled_toolsets=["terminal", "file", "code_execution"],
                                disabled_toolsets=["omit_one"], quiet_mode=True)
    tools = {d["function"]["name"]: d["function"] for d in defs}
    assert missing not in tools
    assert "Do not use it to read" not in tools["terminal"]["description"]


def test_tool_defs_cache_key_sees_config_replacement_with_pinned_mtime(tmp_path):
    """#111105: a same-size config.yaml swapped in with the old mtime must change the memo key."""
    import os
    import shutil

    from tools.schemas import _tool_defs_cache_key
    from tests.waiting import wait_for_ctime_tick

    cfg = tmp_path / "config.yaml"
    cfg.write_text("mcp_servers:\n  aa: {command: a}\n", encoding="utf-8")
    with patch("hermes_cli.config.get_config_path", return_value=cfg):
        before = _tool_defs_cache_key(None, None, False)
        st = cfg.stat()
        wait_for_ctime_tick(tmp_path, st.st_ctime_ns)
        other = tmp_path / "other.yaml"
        other.write_text("mcp_servers:\n  bb: {command: b}\n", encoding="utf-8")
        shutil.copy2(other, cfg)
        os.utime(cfg, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert _tool_defs_cache_key(None, None, False) != before


@pytest.mark.parametrize("bridge_live", [True, False])
def test_execute_code_script_imports_a_deferred_tool_its_bridge_reaches(tmp_path, monkeypatch, bridge_live):
    """#161857: the execute_code description lists deferred sandbox tools, so a script must be able
    to import them whenever the session's tool_call bridge reaches them; without the bridge it can't."""
    from hermes_constants import get_hermes_home
    from tools import schemas as tool_schemas

    monkeypatch.setenv("TERMINAL_ENV", "local")
    (get_hermes_home() / "config.yaml").write_text(
        "tools:\n  tool_search:\n    enabled: 'on'\n    defer: [read_file]\n", encoding="utf-8")
    tool_schemas._clear_tool_defs_cache()
    target = tmp_path / "note.txt"
    target.write_text("deferred-ok", encoding="utf-8")
    direct = ["execute_code", "terminal"] + (["tool_search", "tool_describe", "tool_call"] if bridge_live else [])
    code = f"from hermes_tools import read_file\nprint(read_file({str(target)!r})['content'])"
    try:
        result = json.loads(handle_function_call("execute_code", {"code": code}, task_id="t161857",
                                                 enabled_tools=direct))
    finally:
        tool_schemas._clear_tool_defs_cache()
    if bridge_live:
        assert result["status"] == "success", result
        assert "deferred-ok" in result["output"]
    else:
        assert "cannot import name 'read_file'" in result.get("output", ""), result


class TestNamesARunningReleaseImports:
    """A process that started on a release up to v0.23.5 keeps its loaded modules after `hermes update`
    and reads this file from the new tree. Its code imports these names from it inside functions."""

    def test_the_registry_of_a_release_can_bridge_an_async_handler(self):
        from model_tools import _run_async  # tools/registry.py:1096 at v0.23.5

        async def handler():
            return "ran"

        assert _run_async(handler()) == "ran"

    def test_an_inline_executor_of_a_release_can_build_the_call_ids(self):
        from model_tools import _CallIds  # agent/inline_tool_executors.py:83 at v0.23.5

        ids = _CallIds(task_id="t", session_id="", tool_call_id="c", turn_id="", api_request_id="", conversation_id="v")
        assert ids.hook_kwargs() == {"task_id": "t", "session_id": "", "tool_call_id": "c", "turn_id": "",
                                     "api_request_id": "", "conversation_id": "v"}

    @pytest.mark.parametrize("name, release_caller", [
        ("_AGENT_LOOP_TOOLS", "agent/inline_tool_executors.py:412 at v0.23.5"),
        ("_LEGACY_TOOL_ALIASES", "agent/inline_tool_executors.py:412 at v0.23.5"),
        ("_apply_transform_tool_result_hook", "agent/inline_tool_executors.py:83 at v0.23.5"),
        ("_approval_observability", "agent/inline_tool_executors.py:211 at v0.23.5"),
        ("_emit_post_tool_call_hook", "agent/inline_tool_executors.py:51 at v0.23.5"),
        ("_DYNAMIC_SCHEMA_REWRITERS", "tools/mcp_tool_agent.py:294 at v0.23.5"),
        ("_clear_tool_defs_cache", "tools/mcp_tool_agent.py:202 at v0.23.5"),
        ("_select_tool_names", "tools/mcp_tool_agent.py:279 at v0.23.5"),
        ("_sanitize_tool_error", "tools/registry.py:1045 at v0.23.5"),
        ("_apply_toolset_selection", "hermes_cli/tools_config.py:662 at v0.23.5"),
        ("_LEGACY_TOOLSET_MAP", "hermes_cli/tools_config.py:671 at v0.23.0"),
        ("get_tool_definitions", "pinned catalog plugins"),
        ("handle_function_call", "pinned catalog plugins"),
    ])
    def test_a_release_and_a_pinned_plugin_get_the_code_that_runs(self, name, release_caller):
        import model_tools
        from tools import calls, results, schemas, toolsets

        defined = {module: getattr(module, name, None) for module in (calls, results, schemas, toolsets)}
        assert getattr(model_tools, name) in [value for value in defined.values() if value is not None], release_caller
