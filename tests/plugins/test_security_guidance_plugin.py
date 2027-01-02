"""Tests for the security-guidance plugin.

Covers ``plugins/security-guidance/``:

  * ``patterns.py`` data integrity — every rule has a name, reminder, and at
    least one trigger; names are unique.
  * ``_scan_content`` — true positives (pickle.load, yaml.load, eval,
    dangerouslySetInnerHTML, GitHub Actions workflow), true negatives
    (.md skips Python rules, ``model.eval()`` doesn't trip eval),
    path-only rules (``path_check``), content-only rules
    (``path_filter``).
  * Hooks — ``transform_tool_result`` appends a warning block in warn
    mode and stays out of error results; ``pre_tool_call`` blocks
    writes when ``SECURITY_GUIDANCE_BLOCK=1`` and stays silent
    otherwise.
  * Bundled-plugin discovery via ``PluginManager.discover_and_load``.
"""

import importlib.util
import sys
import types
from itertools import pairwise
from pathlib import Path

import pytest

@pytest.fixture(autouse=True)
def _isolate_env(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("SECURITY_GUIDANCE_BLOCK", raising=False)
    monkeypatch.delenv("SECURITY_GUIDANCE_DISABLE", raising=False)
    yield hermes_home

# ---------------------------------------------------------------------------
# Module loading
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]

def _load_patterns():
    """Import patterns.py in isolation (no plugin glue)."""
    pat_path = _repo_root() / "plugins" / "security-guidance" / "patterns.py"
    spec = importlib.util.spec_from_file_location(
        "security_guidance_patterns_under_test", pat_path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _load_plugin_init():
    """Import the plugin __init__.py with patterns.py as a sibling."""
    plugin_dir = _repo_root() / "plugins" / "security-guidance"
    if "hermes_plugins" not in sys.modules:
        ns = types.ModuleType("hermes_plugins")
        ns.__path__ = []
        sys.modules["hermes_plugins"] = ns
    spec = importlib.util.spec_from_file_location(
        "hermes_plugins.security_guidance",
        plugin_dir / "__init__.py",
        submodule_search_locations=[str(plugin_dir)],
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "hermes_plugins.security_guidance"
    mod.__path__ = [str(plugin_dir)]
    sys.modules["hermes_plugins.security_guidance"] = mod
    spec.loader.exec_module(mod)
    return mod

# ---------------------------------------------------------------------------
# patterns.py data integrity
# ---------------------------------------------------------------------------

class TestPatternsData:

    def test_every_rule_has_required_fields(self):
        p = _load_patterns()
        for rule in p.SECURITY_PATTERNS:
            assert "ruleName" in rule
            assert rule.get("reminder")
            # At least one of substrings/regex/path_check must be present —
            # otherwise the rule could never fire.
            assert any(k in rule for k in ("substrings", "regex", "path_check")), rule

    def test_rule_names_are_unique(self):
        p = _load_patterns()
        names = [r["ruleName"] for r in p.SECURITY_PATTERNS]
        assert len(names) == len(set(names))

# ---------------------------------------------------------------------------
# _scan_content
# ---------------------------------------------------------------------------

class TestScanContent:
    def test_method_call_eval_does_not_trip(self):
        """model.eval() / redis.eval() / spec.eval() must not match eval_injection."""
        mod = _load_plugin_init()
        findings = mod._scan_content("/tmp/foo.py", "model.eval()\nout = model(x)\n")
        assert "eval_injection" not in [n for n, _ in findings]

    def test_subprocess_shell_true_warns(self):
        mod = _load_plugin_init()
        findings = mod._scan_content(
            "/tmp/foo.py", "subprocess.run('ls ' + path, shell=True)\n"
        )
        assert "python_subprocess_shell" in [n for n, _ in findings]

    def test_dangerously_set_inner_html_warns(self):
        mod = _load_plugin_init()
        findings = mod._scan_content(
            "/tmp/foo.tsx", "<div dangerouslySetInnerHTML={{__html: x}} />"
        )
        assert "react_dangerously_set_html" in [n for n, _ in findings]

    def test_github_workflow_path_check_fires_on_path_alone(self):
        """github_actions_workflow has no regex/substring — fires on path."""
        mod = _load_plugin_init()
        findings = mod._scan_content(
            ".github/workflows/test.yml", "name: CI\non: pull_request"
        )
        assert "github_actions_workflow" in [n for n, _ in findings]

    def test_non_workflow_path_doesnt_trip_workflow_rule(self):
        mod = _load_plugin_init()
        findings = mod._scan_content("/tmp/foo.py", "name: CI")
        assert "github_actions_workflow" not in [n for n, _ in findings]

    def test_empty_content_returns_no_findings(self):
        mod = _load_plugin_init()
        assert mod._scan_content("/tmp/foo.py", "") == []

    def test_huge_content_scans_every_window(self):
        mod = _load_plugin_init()
        dangerous = "\npickle.load(open('p.pkl', 'rb'))\n"
        big = "x" * (512 * 1024) + dangerous + "y" * (512 * 1024)

        findings = mod._scan_content("/tmp/foo.py", big)

        assert "pickle_deserialization" in [name for name, _ in findings]

    @pytest.mark.parametrize("shift", (-40, -24, -16, -6, 0, 8))
    def test_a_write_across_a_window_edge_is_judged_like_a_small_one(self, shift):
        """The text on both sides of an edge counts: a call cut in two is still found, and a safe call is
        not reported because the edge hides what makes it safe."""
        mod = _load_plugin_init()
        step = mod._SCAN_WINDOW - mod._SCAN_OVERLAP
        for edge in (step, mod._SCAN_WINDOW):
            pad = "\n" * (edge + shift)
            for line in ("x = pickle.loads(blob)", "x = yaml.load(f, Loader=yaml.SafeLoader)", "model.eval()",
                         "torch.load(path, map_location=device, weights_only=True)"):
                expected = [name for name, _ in mod._scan_content("/tmp/foo.py", line)]
                found = [name for name, _ in mod._scan_content("/tmp/foo.py", pad + line + "\n" * mod._SCAN_WINDOW)]
                assert found == expected, line

    def test_one_search_never_sees_more_than_a_window(self):
        """Some rules backtrack along a whole line, so the size of one search is what bounds the time."""
        mod = _load_plugin_init()
        spans = []

        class Recorder:
            def search(self, content, start=0, end=None):
                spans.append((start, len(content) if end is None else min(end, len(content))))

        size = 3 * mod._SCAN_WINDOW
        assert mod._regex_hits(Recorder(), "x" * size) is False
        assert max(end - start for start, end in spans) <= mod._SCAN_WINDOW
        assert spans[0][0] == 0 and spans[-1][1] == size
        assert all(after[0] < before[1] for before, after in pairwise(spans))

    def test_block_mode_refuses_a_large_write(self, monkeypatch):
        mod = _load_plugin_init()
        monkeypatch.setenv("SECURITY_GUIDANCE_BLOCK", "1")
        content = "x = 1\n" * 100_000 + "import os; os.system(cmd)\n"
        refusal = mod._on_pre_tool_call(tool_name="write_file", args={"path": "/tmp/foo.py", "content": content})
        assert refusal["action"] == "block" and "os_system_injection" in refusal["message"]

# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------

class TestTransformToolResultHook:
    def test_warns_on_write_file_with_dangerous_content(self):
        mod = _load_plugin_init()
        args = {
            "path": "/tmp/foo.py",
            "content": "import pickle\nx = pickle.loads(b)\n",
        }
        result = mod._on_transform_tool_result(
            tool_name="write_file",
            args=args,
            result='{"success": true, "bytes_written": 30}',
        )
        assert isinstance(result, str)
        assert "Security guidance" in result
        assert "pickle_deserialization" in result
        # The original JSON should still be there at the start of the string.
        assert result.startswith('{"success": true')

    def test_no_warn_on_clean_content(self):
        mod = _load_plugin_init()
        args = {"path": "/tmp/foo.py", "content": "import json\nx = json.loads(b)\n"}
        assert (
            mod._on_transform_tool_result(
                tool_name="write_file", args=args, result='{"success": true}'
            )
            is None
        )

    def test_patch_tool_new_string_scanned(self):
        mod = _load_plugin_init()
        args = {
            "path": "/tmp/foo.py",
            "old_string": "x = 1",
            "new_string": "x = eval(user_input)",
        }
        result = mod._on_transform_tool_result(
            tool_name="patch", args=args, result='{"success": true}'
        )
        assert isinstance(result, str)
        assert "eval_injection" in result

    def test_untargeted_tool_skipped(self):
        mod = _load_plugin_init()
        # The plugin only scans write_file/patch/skill_manage. terminal output
        # should pass through untouched.
        args = {"command": "echo pickle.load"}
        assert (
            mod._on_transform_tool_result(
                tool_name="terminal", args=args, result='{"output": "pickle.load"}'
            )
            is None
        )

    def test_disable_kill_switch(self, monkeypatch):
        mod = _load_plugin_init()
        monkeypatch.setenv("SECURITY_GUIDANCE_DISABLE", "1")
        args = {"path": "/tmp/foo.py", "content": "pickle.load(f)\n"}
        assert (
            mod._on_transform_tool_result(
                tool_name="write_file", args=args, result='{"ok": true}'
            )
            is None
        )

    def test_block_mode_makes_transform_hook_quiet(self, monkeypatch):
        """In block mode, pre_tool_call handles the warning; the transform
        hook stays silent so we don't double-emit."""
        mod = _load_plugin_init()
        monkeypatch.setenv("SECURITY_GUIDANCE_BLOCK", "1")
        args = {"path": "/tmp/foo.py", "content": "pickle.load(f)\n"}
        assert (
            mod._on_transform_tool_result(
                tool_name="write_file", args=args, result='{"ok": true}'
            )
            is None
        )

class TestPreToolCallHook:

    def test_blocks_in_block_mode_on_dangerous_pattern(self, monkeypatch):
        mod = _load_plugin_init()
        monkeypatch.setenv("SECURITY_GUIDANCE_BLOCK", "1")
        args = {"path": "/tmp/foo.py", "content": "pickle.load(f)\n"}
        out = mod._on_pre_tool_call(tool_name="write_file", args=args)
        assert isinstance(out, dict)
        assert out["action"] == "block"
        assert "pickle_deserialization" in out["message"]
        assert "SECURITY_GUIDANCE_BLOCK" in out["message"]  # tells user how to disable

    def test_scans_patch_batch_edits_warn_block_path_only_and_malformed(self, monkeypatch):
        mod = _load_plugin_init()
        batch_args = {
            "path": "/tmp/foo.py",
            "edits": [
                {"old_string": "a", "new_string": "pickle.load(f1)\n"},
                {"old_string": "b", "new_string": "pickle.load(f2)\n"},
            ],
        }
        # Warn mode scans edits[].new_string and deduplicates each rule to once per call.
        monkeypatch.delenv("SECURITY_GUIDANCE_BLOCK", raising=False)
        warned = mod._on_transform_tool_result(
            tool_name="patch", args=batch_args, result='{"success": true}'
        )
        assert warned is not None
        assert warned.count("pickle_deserialization") == 1

        # Block mode refuses dangerous patterns inside any batch entry.
        monkeypatch.setenv("SECURITY_GUIDANCE_BLOCK", "1")
        blocked = mod._on_pre_tool_call(tool_name="patch", args=batch_args)
        assert isinstance(blocked, dict) and blocked["action"] == "block"
        assert "pickle_deserialization" in blocked["message"]

        # Path-only rules fire identically on batch deletions and single-edit deletions (new_string="").
        wf_batch = {
            "path": ".github/workflows/release.yml",
            "edits": [{"old_string": "old", "new_string": ""}],
        }
        wf_single = {
            "path": ".github/workflows/release.yml",
            "old_string": "old",
            "new_string": "",
        }
        for wf_args in (wf_batch, wf_single):
            wf_blocked = mod._on_pre_tool_call(tool_name="patch", args=wf_args)
            assert isinstance(wf_blocked, dict) and wf_blocked["action"] == "block"
            assert "github_actions_workflow" in wf_blocked["message"]

        # Blank edit-object placeholders never act as a write payload on their own,
        # and empty writes to non-workflow paths produce no findings.
        for blank_obj in ([{}], [{"old_string": "", "new_string": ""}], [{"new_string": ""}], [{}, {}]):
            assert mod._on_pre_tool_call(
                tool_name="patch",
                args={"path": ".github/workflows/release.yml", "edits": blank_obj},
            ) is None
        assert mod._on_pre_tool_call(
            tool_name="patch", args={"path": "/tmp/plain.py", "old_string": "x", "new_string": ""}
        ) is None

        # Malformed edits (runs pre-validation) never raise.
        for malformed in ("not-a-list", [None, 123, {"new_string": 42}]):
            assert mod._on_pre_tool_call(
                tool_name="patch", args={"path": "/tmp/foo.py", "edits": malformed}
            ) is None

# ---------------------------------------------------------------------------
# Bundled-plugin discovery
# ---------------------------------------------------------------------------

class TestPluginDiscovery:
    def test_manifest_declares_registered_hooks(self):
        """Manifest metadata must use the field consumed by plugin discovery."""
        import hermes_yaml as yaml

        plugin_dir = _repo_root() / "plugins" / "security-guidance"
        manifest = yaml.safe_load(
            (plugin_dir / "plugin.yaml").read_text(encoding="utf-8")
        )
        mod = _load_plugin_init()
        registered = []

        class HookContext:
            def register_hook(self, name, _callback):
                registered.append(name)

        mod.register(HookContext())
        assert set(manifest["provides_hooks"]) == set(registered)
        assert "hooks" not in manifest
