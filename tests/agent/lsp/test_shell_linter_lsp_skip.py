"""Skip the per-file shell linter when LSP will handle the same file.

The per-file ``npx tsc --noEmit FILE.ts`` shell linter cannot see
``tsconfig.json`` (a documented ``tsc`` quirk: explicit file args bypass
the project config), so it defaults to no-lib / ES5 and floods the
agent's lint field with phantom "Cannot find 'Promise' / 'Map' / 'Set' /
'ReadonlySet' / 'Iterable' / 'imul' / …" errors on every edit — up to
25K tokens per patch.  The LSP tier (``tsserver`` via
typescript-language-server) reads tsconfig correctly and surfaces real
diagnostics in the ``lsp_diagnostics`` field of the WriteResult /
PatchResult.

These tests pin the contract:

  - When a language server will check a ``.ts`` / ``.go`` / ``.rs`` file
    (``resolve_server(path).runnable``, a runnable binary included),
    ``_check_lint`` returns ``skipped`` without invoking the shell linter.
  - When LSP is inactive, or no server for the path can run, the shell
    linter runs exactly as before.
  - The skip only applies to extensions in
    ``_SHELL_LINTER_LSP_REDUNDANT`` — ``node --check`` keeps running
    unconditionally because it's fast, file-local, and correct.
  - ``.tsx`` is intentionally NOT in either ``LINTERS`` or
    ``_SHELL_LINTER_LSP_REDUNDANT``: it had no ``LINTERS`` entry
    pre-PR (so it was already implicitly ``skipped`` via the
    ``ext not in LINTERS`` branch) and adding one would have inherited
    ``.ts``'s broken ``tsc --noEmit FILE`` invocation for LSP-disabled
    users.  When LSP IS enabled, ``.tsx`` is still covered by
    typescript-language-server via ``_maybe_lsp_diagnostics`` — the
    diagnostics show up on ``lsp_diagnostics``, not ``lint``.
"""
from unittest.mock import MagicMock, patch

import pytest


def _make_fops():
    from terminal_backends.local import LocalEnvironment
    from tools.builtin.files.operations import ShellFileOperations
    return ShellFileOperations(LocalEnvironment())


@pytest.mark.parametrize("ext", [".ts", ".go", ".rs"])
def test_shell_linter_skipped_when_lsp_will_handle(ext, tmp_path):
    """When a language server will check the path, the shell linter is skipped.

    The shell linter's _exec must NOT be called — that's the whole
    point.  We assert by patching ``_exec`` to raise, so any accidental
    invocation surfaces as a test failure.
    """
    fops = _make_fops()
    src = tmp_path / f"bad{ext}"
    src.write_text("intentionally invalid content\n")

    def _exec_must_not_run(*args, **kwargs):  # pragma: no cover
        raise AssertionError(
            "shell linter was invoked despite LSP claiming the file"
        )

    with patch.object(fops.linter, "_lsp_will_handle", return_value=True), \
         patch.object(fops.shell, "run", side_effect=_exec_must_not_run), \
         patch.object(fops.shell, "has_command", return_value=True):
        result = fops.linter.check(str(src))

    assert result.skipped is True
    assert "LSP" in (result.message or "")


def test_lsp_will_handle_swallows_resolve_exception(tmp_path):
    """A flaky LSP service must never break the shell-linter fallback —
    if ``resolve_server`` raises, we treat the file as "not handled" so the
    shell linter still runs."""
    fops = _make_fops()
    src = tmp_path / "foo.ts"
    src.write_text("const x = 1\n")

    fake_svc = MagicMock()
    fake_svc.resolve_server.side_effect = RuntimeError("server crashed")

    with patch.object(fops.linter, "_lsp_local_only", return_value=True), \
         patch("agent.lsp.get_service", return_value=fake_svc):
        assert fops.linter._lsp_will_handle(str(src)) is False


def test_ts_shell_linter_skipped_when_ancestor_tsconfig_present(tmp_path):
    """A .ts file under a dir tree containing tsconfig.json skips the per-file
    shell tsc EVEN WHEN LSP is inactive — single-file tsc can't read the
    project config, so its diagnostics are pure noise. This closes the
    LSP-disabled gap (the common default).

    shell.run is patched to raise so any accidental shell-linter invocation fails
    the test.
    """
    fops = _make_fops()
    (tmp_path / "tsconfig.json").write_text('{"compilerOptions":{}}\n')
    sub = tmp_path / "src" / "app"
    sub.mkdir(parents=True)
    src = sub / "thing.ts"
    src.write_text("import { x } from '@/store'\nexport const y = x\n")

    def _exec_must_not_run(*args, **kwargs):  # pragma: no cover
        raise AssertionError("shell tsc ran despite an ancestor tsconfig.json")

    with patch.object(fops.linter, "_lsp_local_only", return_value=True), \
         patch.object(fops.linter, "_lsp_will_handle", return_value=False), \
         patch.object(fops.shell, "run", side_effect=_exec_must_not_run), \
         patch.object(fops.shell, "has_command", return_value=True):
        result = fops.linter.check(str(src))

    assert result.skipped is True
    assert "tsconfig.json" in (result.message or "")


def test_ts_shell_linter_runs_when_no_ancestor_tsconfig(tmp_path):
    """Without any ancestor tsconfig.json (a standalone .ts file), the shell
    tsc still runs — the ancestor-skip must not suppress lint for non-project
    files. We assert the managed node linter IS reached (LSP inactive)."""
    fops = _make_fops()
    src = tmp_path / "loose.ts"
    src.write_text("const x: number = 'nope'\n")

    exec_result = MagicMock()
    exec_result.exit_code = 2
    exec_result.stdout = "loose.ts(1,7): error TS2322: Type 'string' ...\n"

    with patch.object(fops.linter, "_lsp_local_only", return_value=True), \
         patch.object(fops.linter, "_lsp_will_handle", return_value=False), \
         patch.object(fops.linter, "_local_workspace_untrusted", return_value=False), \
         patch.object(fops.linter, "_run_managed_node_linter", return_value=exec_result) as exec_mock:
        fops.linter.check(str(src))

    assert exec_mock.called, "tsc should run when there's no project tsconfig"


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
