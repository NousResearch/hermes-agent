"""The ty gate skips a diff that cannot affect Python typing."""

from __future__ import annotations

import argparse

from scripts.ci import lint_baseline
from scripts.code_health import gitio
from tests.ci.lint_baseline.helpers import _git, _init_repo


def test_ty_gate_skips_a_typescript_only_diff(tmp_path, monkeypatch, capfd):
    repo, base = _init_repo(tmp_path)
    (repo / "pkg/app.ts").write_text("export const answer = 42\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "typescript only")
    changes = gitio.changed_files(repo, base, "HEAD")
    assert not lint_baseline._affects_ty(changes)

    # Unknown suffixes fail safe: a .json change still runs the gate.
    (repo / "pkg/data.json").write_text("{}\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "unknown suffix")
    assert lint_baseline._affects_ty(gitio.changed_files(repo, base, "HEAD"))

    monkeypatch.setattr(lint_baseline, "_diff_python_changes", lambda *a, **k: ([], [], {}, changes))
    monkeypatch.setattr(lint_baseline, "_resolve_sha", lambda *a, **k: base)

    def must_not_run(*args, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("ty must not run for a TypeScript-only diff")

    monkeypatch.setattr(lint_baseline, "_run_ty", must_not_run)

    args = argparse.Namespace(repo=repo, head=None, base=base, ty_bin="ty", ty_python=None)
    assert lint_baseline.cmd_ty_gate(args) == 0
    assert "none affect ty" in capfd.readouterr().out
