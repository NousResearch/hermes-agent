"""Behavior contracts and Hypothesis properties for syntax linting, delta filtering, and LSP handoff."""

import ast
import concurrent.futures
import json
import os
import subprocess
import time
import tomllib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ExecuteResult, ShellFileOperations
from tools.builtin.files.lint import (
    _lint_json_inproc as _lint_json,
    _lint_python_inproc as _lint_python,
    _lint_toml_inproc as _lint_toml,
    _lint_yaml_inproc as _lint_yaml,
    _looks_like_linter_unusable,
    _rust_edition_flag,
)
from agent.lsp.check import _format_lsp_block, _post_deferred, _queue_late_verdict
from agent.lsp.manager import ResolveResult
from agent.lsp.servers import SERVERS
from tools.builtin.files.tool import write_file_tool


class _FakeRemoteEnv:
    is_local = False
    uses_host_filesystem = False
    cwd = "/remote"

    def __init__(self, responder):
        self._responder = responder
        self.commands: list[str] = []

    def execute(self, command, **kwargs):
        self.commands.append(command)
        return self._responder(command, kwargs)


@settings(max_examples=25)
@given(obj=st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(-1000, 1000), st.text(max_size=20)),
    lambda children: st.one_of(st.lists(children, max_size=4), st.dictionaries(st.text(max_size=8), children, max_size=4)),
    max_leaves=10,
))
def test_inproc_json_matches_stdlib(obj):
    text = json.dumps(obj)
    ok, err = _lint_json(text)
    assert ok is True and err == ""


@settings(max_examples=20)
@given(src=st.one_of(
    st.text(alphabet="xyz=123 +()\n:#", min_size=1, max_size=40),
    st.sampled_from(["x = 1\n", "def f():\n    return 2\n", "def bad(:\n", "if True\n"]),
))
def test_inproc_python_matches_ast_parse(src):
    ok, _err = _lint_python(src)
    try:
        ast.parse(src)
        expected = True
    except SyntaxError:
        expected = False
    assert ok is expected


def test_python_lint_checks_scope_without_running_the_module():
    assert _lint_python("raise RuntimeError('not executed')\n") == (True, "")
    ok, error = _lint_python("def export():\n    break\n")
    assert not ok and "break" in error and "line 2" in error


def test_inproc_parsers_cover_errors_coding_cookies_and_missing_yaml(monkeypatch):
    # JSON error reports line and column.
    ok, err = _lint_json('{\n  "a": \n}')
    assert not ok and "line" in err and "column" in err

    # TOML valid and invalid.
    ok_t, _ = _lint_toml('k = "v"\n')
    assert ok_t is True
    bad_t, err_t = _lint_toml('[section\nk = "v"')
    assert not bad_t and "TOMLDecodeError" in err_t

    # Python coding cookie (latin-1 bytes decoded via surrogateescape).
    latin_src = "# -*- coding: latin-1 -*-\nx = 'café'\n".encode("latin-1").decode("utf-8", "surrogateescape")
    assert _lint_python(latin_src)[0] is True
    bad_latin = "# -*- coding: latin-1 -*-\nx = 'café\n".encode("latin-1").decode("utf-8", "surrogateescape")
    assert _lint_python(bad_latin)[0] is False

    # YAML valid, custom tags (!Sub / !Ref / !vault), invalid syntax, and missing ruamel/pyyaml.
    assert _lint_yaml("a: !Sub '${Env}-bucket'\nb: !vault secret\n")[0] is True
    ok_y, err_y = _lint_yaml("a: [\nb: 1\n")
    assert not ok_y and err_y

    import builtins
    real_import = builtins.__import__

    def no_yaml(name, *args, **kwargs):
        if name in ("yaml", "ruamel", "ruamel.yaml"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_yaml)
    ok_skip, msg_skip = _lint_yaml("a: 1\n")
    assert ok_skip is True and msg_skip == "__SKIP__"


def test_write_file_fail_closed_syntax_gate_and_json_constants(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))

    # Invalid JSON is refused before touching disk; valid JSON lands.
    bad_json = tmp_path / "bad.json"
    res = json.loads(write_file_tool(str(bad_json), '{"a": }', task_id="tl"))
    assert res.get("error") and not bad_json.exists()

    good_json = tmp_path / "good.json"
    assert not json.loads(write_file_tool(str(good_json), '{"a": 1}\n', task_id="tl")).get("error")
    assert good_json.read_text() == '{"a": 1}\n'

    # Nonstandard JSON constants (NaN/Infinity) refused when newly introduced, allowed when pre-existing.
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    nan_file = tmp_path / "nan.json"
    refused = ops.write_file(str(nan_file), '{"x": NaN}\n')
    assert refused.error and "NaN" in refused.error
    nan_file.write_text('{"x": NaN, "y": 1}\n', encoding="utf-8")
    kept = ops.write_file(str(nan_file), '{"x": NaN, "y": 2}\n')
    assert not kept.error

    # Custom-tagged YAML is valid; broken Python warns non-blockingly (never hard-refused).
    yml = tmp_path / "stack.yaml"
    assert not json.loads(write_file_tool(str(yml), "Bucket: !Ref MyBucket\n", task_id="tl")).get("error")
    py = tmp_path / "broken.py"
    py_res = json.loads(write_file_tool(str(py), "def f(:\n    pass\n", task_id="tl"))
    assert not py_res.get("error") and py.exists()
    assert py_res["lint"]["status"] == "error"


def test_linter_check_edge_cases_cat_failure_unusable_and_delta(tmp_path, monkeypatch):
    # Unsupported extension skips.
    env = _FakeRemoteEnv(lambda cmd, kw: {"output": "", "returncode": 0})
    ops = ShellFileOperations(env, cwd="/remote")
    assert ops.linter.check("/remote/file.unknown_ext").skipped is True

    # Inproc extension without inline content falls back to shell cat; cat failure skips.
    fail_cat = _FakeRemoteEnv(lambda cmd, kw: {"output": "no such file", "returncode": 1})
    assert ShellFileOperations(fail_cat, cwd="/remote").linter.check("/remote/a.py").skipped is True

    # Inproc YAML skip (__SKIP__) bubbles out as skipped LintResult.
    with patch.dict("tools.builtin.files.lint.LINTERS_INPROC", {".yaml": lambda _s: (True, "__SKIP__")}):
        r_skip = ops.linter.check("/remote/a.yaml", content="a: 1\n")
        assert r_skip.skipped is True

    # Path with curly braces must not raise KeyError; missing binary skips; ANSI unusable output skips.
    def shell_responder(cmd, _kw):
        if cmd.startswith("command -v "):
            return {"output": "yes\n", "returncode": 0}
        if "unusable.go" in cmd:
            return {"output": "\x1b[31mgo: cannot find main module\x1b[0m\n", "returncode": 1}
        if "bad" in cmd:
            return {"output": "SyntaxError: Unexpected token", "returncode": 1}
        return {"output": "", "returncode": 0}

    js_ops = ShellFileOperations(_FakeRemoteEnv(shell_responder), cwd="/remote")
    r_brace = js_ops.linter.check("/remote/{test}_file.js")
    assert r_brace.success is True
    assert any("{test}" in c for c in js_ops.env.commands)

    r_bad = js_ops.linter.check("/remote/bad.js")
    assert r_bad.success is False and "SyntaxError" in r_bad.output

    r_unusable = js_ops.linter.check("/remote/unusable.go")
    assert r_unusable.skipped is True and "not usable" in r_unusable.message
    assert "\x1b[" not in r_unusable.message
    assert _looks_like_linter_unusable("go", "go: cannot find main module")
    assert not _looks_like_linter_unusable("node", "SyntaxError")

    miss_ops = ShellFileOperations(_FakeRemoteEnv(lambda _c, _k: {"output": "", "returncode": 1}), cwd="/remote")
    assert miss_ops.linter.check("/remote/a.js").skipped is True

    # Delta: clean -> broken reports error; pre-existing unchanged flagged pre-existing; mixed filters pre.
    d_clean_broken = ops.linter.delta("/remote/d.py", pre_content="x = 1\n", post_content="def a(:\n")
    assert not d_clean_broken.success and "pre-existing" not in (d_clean_broken.message or "").lower()

    pre_broken = "def a(:\n    pass\n"
    post_same = "def a(:\n    pass\n\nprint(42)\n"
    d_pre = ops.linter.delta("/remote/d.py", pre_content=pre_broken, post_content=post_same)
    assert not d_pre.success and "pre-existing" in (d_pre.message or "").lower()

    with patch.object(ops.linter, "check", side_effect=[
        SimpleNamespace(success=False, skipped=False, output="err1\nerr2", message=""),
        SimpleNamespace(success=False, skipped=False, output="err1", message=""),
    ]):
        d_mix = ops.linter.delta("/remote/m.py", pre_content="old", post_content="new")
        assert not d_mix.success and "err2" in d_mix.output and "err1" not in d_mix.output

    # A shell linter reads the file on disk, never ``pre_content``: its errors are reported as they
    # are, from one run, not relabelled as pre-existing.
    before = len(js_ops.env.commands)
    d_shell = js_ops.linter.delta("/remote/bad.js", pre_content="let ok = 1\n", post_content="let = \n")
    assert not d_shell.success and "SyntaxError" in d_shell.output and not d_shell.message
    assert len([c for c in js_ops.env.commands[before:] if "node --check" in c]) == 1


@pytest.mark.platforms("posix")
def test_managed_node_linter_pm_only_timeout_and_missing(tmp_path, monkeypatch):
    from hermes_constants import with_hermes_node_path

    # Build a fake PM node bin and a user PATH node bin.
    pm_bin = tmp_path / "pm-bin"
    pm_bin.mkdir()
    pm_node = pm_bin / "node"
    pm_node.write_text('#!/bin/sh\necho "pm-node $*"\n', encoding="utf-8")
    pm_node.chmod(0o755)

    user_bin = tmp_path / "user-bin"
    user_bin.mkdir()
    user_node = user_bin / "node"
    user_node.write_text('#!/bin/sh\necho "user-node $*"\nexit 1\n', encoding="utf-8")
    user_node.chmod(0o755)

    target = tmp_path / "app.js"
    target.write_text("const x = 1;\n", encoding="utf-8")
    monkeypatch.setenv("PATH", f"{user_bin}:{os.environ.get('PATH', '')}")

    store = [str(pm_bin)]
    monkeypatch.setattr(
        "hermes_constants.with_hermes_node_path",
        lambda env: {**env, "PATH": os.pathsep.join(store)},
    )
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    with patch.object(ops.linter, "_lsp_will_handle", return_value=False), \
         patch.object(ops.linter, "_local_workspace_untrusted", return_value=False):
        r_ok = ops.linter.check(str(target))
        assert r_ok.success is True and "pm-node" in r_ok.output

        # TimeoutExpired -> exit code 124 (failed lint with timeout message).
        with patch("tools.builtin.files.lint.subprocess.run", side_effect=subprocess.TimeoutExpired("node", 30)):
            r_to = ops.linter.check(str(target))
            assert not r_to.success and "timed out" in r_to.output

        # Missing PM node -> skipped, never falls back to user PATH node.
        store.clear()
        r_miss = ops.linter.check(str(target))
        assert r_miss.skipped is True and "Hermes-managed Node" in r_miss.message

    # Keep import referenced for type checkers.
    assert callable(with_hermes_node_path)


def test_linter_tsconfig_and_untrusted_workspace_skip(tmp_path):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    # Ancestor tsconfig.json causes .ts shell lint to skip.
    (tmp_path / "tsconfig.json").write_text("{}", encoding="utf-8")
    sub = tmp_path / "src"
    sub.mkdir()
    ts = sub / "a.ts"
    ts.write_text("export const a: number = 1;\n", encoding="utf-8")
    assert ops.linter._has_ancestor_tsconfig(str(ts)) is True
    assert ops.linter.check(str(ts)).skipped is True

    # Untrusted local workspace skips project-toolchain linters (.rs / .ts).
    rs = sub / "a.rs"
    rs.write_text("fn main() {}\n", encoding="utf-8")
    with patch.object(ops.linter, "_lsp_will_handle", return_value=False), \
         patch.object(ops.linter, "_local_workspace_untrusted", return_value=True):
        r_untrusted = ops.linter.check(str(rs))
        assert r_untrusted.skipped is True and "untrusted" in r_untrusted.message.lower()

    # LSP handling skips LSP-redundant shell linters (.rs / .go / .ts).
    with patch.object(ops.linter, "_lsp_will_handle", return_value=True):
        r_lsp = ops.linter.check(str(rs))
        assert r_lsp.skipped is True and "LSP" in r_lsp.message


def test_rust_edition_flag_resolution(tmp_path):
    # rustfmt never reads Cargo.toml and defaults to edition 2015, so _rust_edition_flag
    # feeds it the crate's real edition. Cover each resolution path.

    # Explicit package.edition -> that edition.
    plain = tmp_path / "plain"
    (plain / "src").mkdir(parents=True)
    (plain / "Cargo.toml").write_text('[package]\nname = "p"\nedition = "2021"\n', encoding="utf-8")
    plain_rs = plain / "src" / "lib.rs"
    plain_rs.write_text("fn main() {}\n", encoding="utf-8")
    assert _rust_edition_flag(str(plain_rs)) == " --edition 2021"

    # edition.workspace = true -> resolved from the workspace-root manifest.
    ws = tmp_path / "ws"
    (ws / "m" / "src").mkdir(parents=True)
    (ws / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["m"]\n[workspace.package]\nedition = "2024"\n', encoding="utf-8"
    )
    (ws / "m" / "Cargo.toml").write_text('[package]\nname = "m"\nedition.workspace = true\n', encoding="utf-8")
    ws_rs = ws / "m" / "src" / "lib.rs"
    ws_rs.write_text("fn main() {}\n", encoding="utf-8")
    assert _rust_edition_flag(str(ws_rs)) == " --edition 2024"

    # An rustfmt.toml with an edition wins: rustfmt honors it, so we add nothing.
    override = tmp_path / "override"
    (override / "src").mkdir(parents=True)
    (override / "Cargo.toml").write_text('[package]\nname = "o"\nedition = "2018"\n', encoding="utf-8")
    (override / "rustfmt.toml").write_text('edition = "2021"\n', encoding="utf-8")
    override_rs = override / "src" / "lib.rs"
    override_rs.write_text("fn main() {}\n", encoding="utf-8")
    assert _rust_edition_flag(str(override_rs)) == ""

    # No Cargo.toml anywhere -> no edition, keep rustfmt's prior behavior.
    bare = tmp_path / "bare"
    bare.mkdir()
    bare_rs = bare / "lib.rs"
    bare_rs.write_text("fn main() {}\n", encoding="utf-8")
    assert _rust_edition_flag(str(bare_rs)) == ""


def test_lsp_diagnostics_pipeline_all_verdict_paths(tmp_path, monkeypatch):
    from agent.lsp import deferred

    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    target = tmp_path / "mod.py"
    target.write_text("x = 1\n", encoding="utf-8")
    abs_p = os.path.abspath(str(target))
    owner = "lint-contract-owner"

    # 1. future is None -> restores carried note, returns "".
    svc = MagicMock()
    svc.resolve_server.return_value = ResolveResult(server=SERVERS[0], root=str(tmp_path))
    svc.start_edit_check.return_value = None
    with patch("agent.lsp.get_service", return_value=svc), \
         patch.object(deferred, "current_owner", return_value=owner), \
         patch.object(deferred, "take", return_value="older-note"), \
         patch.object(deferred, "restore") as mock_restore:
        assert ops.linter.lsp_diagnostics(str(target), pre_content="a", post_content="b") == ""
        mock_restore.assert_called_once_with(owner, abs_p, ("older-note",))

    # 2. Inline TimeoutError -> tracks pending and attaches deferred callback.
    pending_fut: concurrent.futures.Future = concurrent.futures.Future()
    svc.start_edit_check.return_value = pending_fut
    with patch("agent.lsp.get_service", return_value=svc), \
         patch.object(deferred, "current_owner", return_value=owner), \
         patch.object(deferred, "take", return_value=None), \
         patch("agent.lsp.check.inline_wait", return_value=0.001), \
         patch.object(deferred, "track_pending", return_value="tok-1") as mock_track, \
         patch.object(deferred, "settled") as mock_settled, \
         patch.object(deferred, "post") as mock_post:
        assert ops.linter.lsp_diagnostics(str(target), started=time.monotonic() - 10.0) == ""
        mock_track.assert_called_once_with(owner)
        # Complete the future late with a real diagnostic and verify _post_deferred posts + settles.
        diag = [{"severity": 1, "message": "undefined name", "range": {"start": {"line": 0, "character": 0}}}]
        with patch("agent.lsp.reporter.report_for_file", return_value="ERROR [1:1] undefined name"):
            pending_fut.set_result(SimpleNamespace(superseded=False, diagnostics=diag, carry=(), baseline_text="a"))
        mock_post.assert_called_once()
        mock_settled.assert_called_once_with(owner, "tok-1")

    # 3. Inline superseded and diagnostics=None paths.
    sup_fut: concurrent.futures.Future = concurrent.futures.Future()
    sup_fut.set_result(SimpleNamespace(superseded=True, diagnostics=None, carry=()))
    svc.start_edit_check.return_value = sup_fut
    with patch("agent.lsp.get_service", return_value=svc), \
         patch.object(deferred, "current_owner", return_value=owner), \
         patch.object(deferred, "take", return_value=None):
        assert ops.linter.lsp_diagnostics(str(target)) == ""

    none_fut: concurrent.futures.Future = concurrent.futures.Future()
    none_fut.set_result(SimpleNamespace(superseded=False, diagnostics=None, carry=("c1",)))
    svc.start_edit_check.return_value = none_fut
    with patch("agent.lsp.get_service", return_value=svc), \
         patch.object(deferred, "current_owner", return_value=owner), \
         patch.object(deferred, "take", return_value=None), \
         patch.object(deferred, "restore") as mock_restore:
        assert ops.linter.lsp_diagnostics(str(target)) == ""
        mock_restore.assert_called_once_with(owner, abs_p, ("c1",))

    # 4. Inline future raising exception restores carry and swallows.
    err_fut: concurrent.futures.Future = concurrent.futures.Future()
    err_fut.set_exception(RuntimeError("boom"))
    svc.start_edit_check.return_value = err_fut
    with patch("agent.lsp.get_service", return_value=svc), \
         patch.object(deferred, "current_owner", return_value=owner), \
         patch.object(deferred, "take", return_value="old"), \
         patch.object(deferred, "restore") as mock_restore:
        assert ops.linter.lsp_diagnostics(str(target)) == ""
        mock_restore.assert_called_once_with(owner, abs_p, ("old",))

    # 5. _queue_late_verdict cancelled / failed / superseded / None-diagnostics + _format_lsp_block.
    assert _format_lsp_block(abs_p, [], "hdr") == ""
    with patch("agent.lsp.reporter.report_for_file", side_effect=RuntimeError("fmt fail")):
        assert _format_lsp_block(abs_p, [{"m": 1}], "hdr") == ""

    canc_fut: concurrent.futures.Future = concurrent.futures.Future()
    canc_fut.cancel()
    with patch.object(deferred, "restore") as r_canc:
        _queue_late_verdict(owner, abs_p, canc_fut, ("c",))
        r_canc.assert_called_once_with(owner, abs_p, ("c",))

    fail_fut: concurrent.futures.Future = concurrent.futures.Future()
    fail_fut.set_exception(ValueError("late boom"))
    with patch.object(deferred, "restore") as r_fail:
        _queue_late_verdict(owner, abs_p, fail_fut, ("c",))
        r_fail.assert_called_once_with(owner, abs_p, ("c",))

    late_sup: concurrent.futures.Future = concurrent.futures.Future()
    late_sup.set_result(SimpleNamespace(superseded=True, diagnostics=None, carry=()))
    with patch.object(deferred, "restore") as r_sup, patch.object(deferred, "post") as p_sup:
        _queue_late_verdict(owner, abs_p, late_sup, ("c",))
        assert not r_sup.called and not p_sup.called

    late_none: concurrent.futures.Future = concurrent.futures.Future()
    late_none.set_result(SimpleNamespace(superseded=False, diagnostics=None, carry=("k",)))
    with patch.object(deferred, "restore") as r_none:
        _queue_late_verdict(owner, abs_p, late_none, ("c",))
        r_none.assert_called_once_with(owner, abs_p, ("k",))

    # _post_deferred always settles even on failure.
    with patch.object(deferred, "settled") as settled_mock, patch.object(deferred, "restore"):
        _post_deferred(owner, abs_p, fail_fut, (), "tok-2")
        settled_mock.assert_called_once_with(owner, "tok-2")


@pytest.mark.platforms("windows")
def test_shell_linter_uses_native_windows_path():
    commands: list[str] = []

    def responder(cmd, _kw):
        commands.append(cmd)
        if cmd.startswith("command -v "):
            return {"output": "yes\n", "returncode": 0}
        return {"output": "", "returncode": 0}

    ops = ShellFileOperations(_FakeRemoteEnv(responder), cwd="C:/Users/alice")
    res = ops.linter.check(r"C:\Users\alice\app\main.js")
    assert res.skipped is False
    node_cmds = [c for c in commands if "node --check" in c]
    assert node_cmds and "C:/Users/alice/app/main.js" in node_cmds[0]


_OPERAND_STUB = """#!/bin/sh
# Stands in for a linter: like the real ones, it takes an argument starting with - or @ for an
# option or a response file, and anything else for the file to check.
for last; do :; done
case "$last" in
  -*|@*) echo "not a file argument: $last"; exit 2 ;;
esac
[ -f "$last" ] && echo "checked $last"
"""


def _stub_linters(directory, *names):
    directory.mkdir()
    for name in names:
        (directory / name).write_text(_OPERAND_STUB, encoding="utf-8")
        (directory / name).chmod(0o755)
    return directory


class _SandboxShellEnv:
    """A backend whose files are not the host's: every command runs through a real shell in its own directory."""

    is_local = False
    uses_host_filesystem = False

    def __init__(self, cwd, path_dir):
        self.cwd = str(cwd)
        self._env = {**os.environ, "PATH": f"{path_dir}{os.pathsep}{os.environ.get('PATH', '')}"}

    def execute(self, command, **kwargs):
        proc = subprocess.run(
            ["bash", "-c", command], cwd=kwargs.get("cwd") or self.cwd, env=self._env,
            input=kwargs.get("stdin_data"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        return {"output": proc.stdout, "returncode": proc.returncode}


@pytest.mark.platforms("posix")
def test_shell_linters_check_files_named_like_options(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    stubs = _stub_linters(tmp_path / "bin", "node", "npx", "go", "rustfmt")
    ops = ShellFileOperations(_SandboxShellEnv(work, stubs), cwd=str(work))

    # A relative name is sent to the backend as written (V4A headers on a sandboxed backend).
    written = ops.write_file("@opts.ts", "export const x = 1;\n")
    assert written.error is None and written.lint == {"status": "ok", "output": "checked ./@opts.ts"}

    for name in ("-a.js", "--verbose.go", "-check.rs", "@list.js"):
        (work / name).write_text("x\n", encoding="utf-8")
        result = ops.linter.check(name)
        assert result.success is True and result.output == f"checked ./{name}", name

    # The read an in-process linter falls back to when it was not handed the content.
    (work / "-n.py").write_text("x = 1\n", encoding="utf-8")
    assert ops.linter.check("-n.py").success is True
    (work / "-n.json").write_text("{", encoding="utf-8")
    broken = ops.linter.check("-n.json")
    assert broken.success is False and "JSONDecodeError" in broken.output

    # Other names reach the linter unchanged.
    (work / "sub").mkdir()
    (work / "sub" / "-b.js").write_text("x\n", encoding="utf-8")
    assert ops.linter.check("sub/-b.js").output == "checked sub/-b.js"
    assert ops.linter.check(str(work / "-a.js")).output == f"checked {work / '-a.js'}"


@pytest.mark.platforms("posix")
def test_managed_node_linter_checks_a_file_named_like_an_option(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    pm_bin = _stub_linters(tmp_path / "pm-bin", "node")
    monkeypatch.setattr("hermes_constants.with_hermes_node_path", lambda env: {**env, "PATH": str(pm_bin)})
    ops = ShellFileOperations(LocalEnvironment(cwd=str(work)), cwd=str(work))

    written = ops.write_file("--flag.js", "const x = 1;\n")

    assert written.error is None and (work / "--flag.js").read_text(encoding="utf-8") == "const x = 1;\n"
    assert written.lint == {"status": "ok", "output": "checked ./--flag.js"}
