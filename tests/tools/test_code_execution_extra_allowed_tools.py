"""Tests for code_execution.extra_allowed_tools (opt-in sandbox allowlist extension).

The key may add only the Tool Search bridge tools (tool_search, tool_describe,
tool_call) to the execute_code sandbox allowlist. The union happens before the
session intersection, so the fail-closed property of _sandbox_tools_for holds.
"""

import inspect
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("TERMINAL_ENV", "local")

from tools.code_execution_tool import (
    SANDBOX_ALLOWED_TOOLS,
    _configured_extra_allowed_tools,
    _effective_sandbox_allowed_tools,
    _sandbox_tools_for,
    build_execute_code_schema,
    generate_hermes_tools_module,
)

BRIDGE_TOOLS = ("tool_search", "tool_describe", "tool_call")
LOAD_CONFIG = "tools.code_execution_tool._load_config"


def _cfg(value):
    return patch(LOAD_CONFIG, return_value={"extra_allowed_tools": value})


class TestBaseConstantUnchanged(unittest.TestCase):
    def test_sandbox_allowed_tools_is_exactly_seven(self):
        self.assertEqual(
            SANDBOX_ALLOWED_TOOLS,
            frozenset({"web_search", "web_extract", "read_file", "write_file",
                       "search_files", "patch", "terminal"}),
        )


class TestDefaultConfig(unittest.TestCase):
    """A. Default config: behaviour identical to before the key existed."""

    def test_real_default_config_none(self):
        self.assertEqual(_sandbox_tools_for(None), SANDBOX_ALLOWED_TOOLS)
        self.assertEqual(len(_sandbox_tools_for(None)), 7)

    def test_real_default_config_tool_call_not_admitted(self):
        self.assertEqual(_sandbox_tools_for(["tool_call", "web_search"]),
                         frozenset({"web_search"}))

    def test_key_absent_none(self):
        with patch(LOAD_CONFIG, return_value={}):
            self.assertEqual(_sandbox_tools_for(None), SANDBOX_ALLOWED_TOOLS)
            self.assertEqual(_configured_extra_allowed_tools(), frozenset())
            self.assertEqual(_effective_sandbox_allowed_tools(), SANDBOX_ALLOWED_TOOLS)

    def test_key_absent_tool_call_not_admitted(self):
        with patch(LOAD_CONFIG, return_value={}):
            self.assertEqual(_sandbox_tools_for(["tool_call", "web_search"]),
                             frozenset({"web_search"}))

    def test_empty_list_identical_to_default(self):
        with _cfg([]):
            self.assertEqual(_sandbox_tools_for(None), SANDBOX_ALLOWED_TOOLS)
            self.assertEqual(_sandbox_tools_for(["tool_call", "web_search"]),
                             frozenset({"web_search"}))


class TestConfiguredToolCall(unittest.TestCase):
    """B/C. Opt-in admits tool_call, still fail-closed against the session."""

    def test_admitted_when_in_session(self):
        with _cfg(["tool_call"]):
            self.assertEqual(_sandbox_tools_for(["tool_call", "web_search"]),
                             frozenset({"web_search", "tool_call"}))

    def test_none_gives_base_plus_tool_call(self):
        with _cfg(["tool_call"]):
            self.assertEqual(_sandbox_tools_for(None),
                             SANDBOX_ALLOWED_TOOLS | {"tool_call"})

    def test_fail_closed_when_not_in_session(self):
        with _cfg(["tool_call"]):
            self.assertEqual(_sandbox_tools_for(["web_search"]),
                             frozenset({"web_search"}))

    def test_fail_closed_empty_session_grant(self):
        with _cfg(["tool_call"]):
            self.assertEqual(_sandbox_tools_for([]), frozenset())

    def test_all_three_bridge_tools(self):
        with _cfg(list(BRIDGE_TOOLS)):
            self.assertEqual(_configured_extra_allowed_tools(), frozenset(BRIDGE_TOOLS))
            self.assertEqual(_effective_sandbox_allowed_tools(),
                             SANDBOX_ALLOWED_TOOLS | frozenset(BRIDGE_TOOLS))

    def test_base_constant_not_mutated_by_config(self):
        with _cfg(list(BRIDGE_TOOLS)):
            _effective_sandbox_allowed_tools()
            _sandbox_tools_for(None)
        self.assertEqual(len(SANDBOX_ALLOWED_TOOLS), 7)
        self.assertFalse(set(BRIDGE_TOOLS) & set(SANDBOX_ALLOWED_TOOLS))


class TestInvalidValues(unittest.TestCase):
    """D/E. Ineligible names dropped; non-list ignored whole; no exceptions."""

    def test_unknown_names_dropped_valid_kept(self):
        with _cfg(["tool_call", "delegate_task", "terminal_root"]):
            with self.assertLogs("tools.code_execution_tool", level="WARNING"):
                eff = _effective_sandbox_allowed_tools()
        self.assertIn("tool_call", eff)
        self.assertNotIn("delegate_task", eff)
        self.assertNotIn("terminal_root", eff)
        self.assertEqual(eff, SANDBOX_ALLOWED_TOOLS | {"tool_call"})

    def test_unknown_names_not_admitted_even_if_in_session(self):
        with _cfg(["delegate_task"]):
            with self.assertLogs("tools.code_execution_tool", level="WARNING"):
                got = _sandbox_tools_for(["delegate_task", "web_search"])
        self.assertEqual(got, frozenset({"web_search"}))

    def test_string_value_ignored_whole(self):
        with _cfg("tool_call"):
            with self.assertLogs("tools.code_execution_tool", level="WARNING"):
                eff = _effective_sandbox_allowed_tools()
        self.assertEqual(eff, SANDBOX_ALLOWED_TOOLS)

    def test_string_value_does_not_leak_into_session_intersection(self):
        with _cfg("tool_call"):
            with self.assertLogs("tools.code_execution_tool", level="WARNING"):
                got = _sandbox_tools_for(["tool_call", "web_search"])
        self.assertEqual(got, frozenset({"web_search"}))

    def test_other_non_list_types_ignored(self):
        for bad in ({"tool_call": True}, 5, True, None):
            with self.subTest(bad=bad), _cfg(bad):
                with self.assertLogs("tools.code_execution_tool", level="WARNING"):
                    self.assertEqual(_configured_extra_allowed_tools(), frozenset())
                    self.assertEqual(_effective_sandbox_allowed_tools(),
                                     SANDBOX_ALLOWED_TOOLS)

    def test_all_ineligible_list_equals_base(self):
        with _cfg(["web_search", "terminal", "nonsense"]):
            with self.assertLogs("tools.code_execution_tool", level="WARNING"):
                self.assertEqual(_configured_extra_allowed_tools(), frozenset())
                self.assertEqual(_effective_sandbox_allowed_tools(),
                                 SANDBOX_ALLOWED_TOOLS)

    def test_valid_config_logs_no_warning(self):
        with _cfg(["tool_call", "tool_search"]):
            with self.assertNoLogs("tools.code_execution_tool", level="WARNING"):
                _configured_extra_allowed_tools()


class TestGeneratedModuleStubs(unittest.TestCase):
    """F. The bridge stubs are real callables forwarding kwargs to _call."""

    def test_bridge_stubs_callable_and_forward_kwargs(self):
        for transport in ("uds", "file"):
            src = generate_hermes_tools_module(
                ["tool_call", "tool_search", "tool_describe", "web_search"],
                transport=transport)
            namespace = {"__name__": "hermes_tools"}
            exec(compile(src, "hermes_tools.py", "exec"), namespace)
            calls = []
            namespace["_call"] = lambda name, args: calls.append((name, args)) or "ok"
            for name in BRIDGE_TOOLS:
                self.assertTrue(callable(namespace.get(name)), f"{transport}:{name}")
                params = inspect.signature(namespace[name]).parameters
                self.assertTrue(params, f"{transport}:{name} has no params")
                kwargs = {p: f"<{name}.{p}>" for p in params}
                calls.clear()
                self.assertEqual(namespace[name](**kwargs), "ok")
                self.assertEqual(calls, [(name, kwargs)], f"{transport}:{name}")

    def test_bridge_stub_signatures(self):
        src = generate_hermes_tools_module(list(BRIDGE_TOOLS))
        namespace = {"__name__": "hermes_tools"}
        exec(compile(src, "hermes_tools.py", "exec"), namespace)
        sig = lambda n: inspect.signature(namespace[n]).parameters
        self.assertEqual(list(sig("tool_search")), ["queries", "limit"])
        self.assertEqual(sig("tool_search")["limit"].default, 5)
        self.assertEqual(list(sig("tool_describe")), ["names"])
        self.assertEqual(list(sig("tool_call")), ["calls"])

    def test_bridge_stubs_default_limit_forwarded(self):
        src = generate_hermes_tools_module(["tool_search"])
        namespace = {"__name__": "hermes_tools"}
        exec(compile(src, "hermes_tools.py", "exec"), namespace)
        calls = []
        namespace["_call"] = lambda name, args: calls.append((name, args)) or "ok"
        namespace["tool_search"](["x"])
        self.assertEqual(calls, [("tool_search", {"queries": ["x"], "limit": 5})])

    def test_bridge_stubs_absent_when_not_enabled(self):
        src = generate_hermes_tools_module(["web_search"])
        namespace = {"__name__": "hermes_tools"}
        exec(compile(src, "hermes_tools.py", "exec"), namespace)
        for name in BRIDGE_TOOLS:
            self.assertFalse(callable(namespace.get(name)), name)


class TestSchemaDocs(unittest.TestCase):
    """G. Docs appear only when the tool is admitted."""

    def test_schema_mentions_tool_call_when_admitted(self):
        schema = build_execute_code_schema(frozenset({"tool_call"}) | SANDBOX_ALLOWED_TOOLS)
        self.assertIn("tool_call", schema["description"])

    def test_schema_mentions_each_bridge_tool_when_admitted(self):
        for name in BRIDGE_TOOLS:
            with self.subTest(name=name):
                schema = build_execute_code_schema(frozenset({name}) | SANDBOX_ALLOWED_TOOLS)
                self.assertIn(name, schema["description"])

    def test_default_schema_does_not_mention_tool_call(self):
        schema = build_execute_code_schema(SANDBOX_ALLOWED_TOOLS)
        self.assertNotIn("tool_call(", schema["description"])
        self.assertNotIn("tool_call", schema["description"])

    def test_default_schema_none_does_not_mention_bridge(self):
        with patch(LOAD_CONFIG, return_value={}):
            schema = build_execute_code_schema()
        for name in BRIDGE_TOOLS:
            self.assertNotIn(name + "(", schema["description"])


class TestRewriteExecuteCode(unittest.TestCase):
    """H. model_tools._rewrite_execute_code honours the config."""

    def _available(self):
        return {"tool_call", "web_search"} | set(SANDBOX_ALLOWED_TOOLS)

    def _rewrite(self):
        from model_tools import _rewrite_execute_code
        td = {"type": "function", "function": build_execute_code_schema()}
        return _rewrite_execute_code(td, self._available())

    def test_config_enabled_mentions_tool_call(self):
        with _cfg(["tool_call"]):
            schema = self._rewrite()
        self.assertIn("tool_call", schema["function"]["description"])

    def test_default_config_does_not_mention_tool_call(self):
        schema = self._rewrite()
        self.assertNotIn("tool_call", schema["function"]["description"])

    def test_config_enabled_but_tool_unavailable_not_mentioned(self):
        from model_tools import _rewrite_execute_code
        td = {"type": "function", "function": build_execute_code_schema()}
        with _cfg(["tool_call"]):
            schema = _rewrite_execute_code(td, set(SANDBOX_ALLOWED_TOOLS))
        self.assertNotIn("tool_call", schema["function"]["description"])


if __name__ == "__main__":
    unittest.main()
