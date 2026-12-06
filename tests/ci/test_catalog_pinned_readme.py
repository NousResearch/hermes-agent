"""The pinned-source gate's README-reachability check, end to end through ``validate_entry``.

Linux-only like its plugin-catalog-ci.yml job: the gate runs git and ``hermes plugins validate``
under GNU ``timeout``. The file-level branches are pinned host-independently in
``test_catalog_pinned_confinement.py``; these cases prove the check is wired into the gate —
a total miss is an ``EntryRejected`` (one ``::error file=<entry>::`` line and exit 1 from
``main``), a root-only README is a warning that still passes, and ``readme: false`` is silent.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "ci"))

import catalog_validate_pinned_entries as gate

pytestmark = pytest.mark.platforms("linux")

REPO_URL = "https://fixture.invalid/repo"
ROOT = Path(__file__).resolve().parents[2]


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
                          cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _origin(tmp_path, *, subdir_readme=None, root_readme=None):
    """A pinned plugin repo; a README argument is the file's content (``\"`` = zero-byte)."""
    origin = tmp_path / "origin"
    (origin / "plugin").mkdir(parents=True)
    (origin / "plugin" / "plugin.yaml").write_text("name: fixture\n", encoding="utf-8")
    if subdir_readme is not None:
        (origin / "plugin" / "README.md").write_text(subdir_readme, encoding="utf-8")
    if root_readme is not None:
        (origin / "README.md").write_text(root_readme, encoding="utf-8")
    _git(origin, "init", "-q")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-qm", "x")
    return origin


@pytest.fixture
def pinned_env(tmp_path, monkeypatch):
    """`hermes` stubbed to pass, the clone redirected at the fixture origin, payload scan home set."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "hermes"
    stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{Path(sys.executable).parent}:{os.environ['PATH']}")
    monkeypatch.setenv("GITHUB_WORKSPACE", str(ROOT))
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    (tmp_path / "work").mkdir()
    return tmp_path


def _serve(tmp_path, origin, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{origin.as_uri()}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", REPO_URL)


def _entry(tmp_path, origin, **fields):
    entry = tmp_path / "entry.yaml"
    entry.write_text(f"repo: {REPO_URL}\nsha: {_git(origin, 'rev-parse', 'HEAD')}\nsubdir: plugin\n"
                     + "".join(f"{k}: {v}\n" for k, v in fields.items()), encoding="utf-8")
    return str(entry)


def test_no_readme_anywhere_fails_the_gate(tmp_path, pinned_env, monkeypatch):
    origin = _origin(tmp_path)
    _serve(tmp_path, origin, monkeypatch)
    with pytest.raises(gate.EntryRejected, match="no README.md in subdir 'plugin' or at the repo root"):
        gate.validate_entry(_entry(tmp_path, origin), str(tmp_path / "work"), core_version="0.23.5")


def test_no_readme_anywhere_is_one_error_line_and_a_nonzero_exit(tmp_path, pinned_env, monkeypatch, capsys):
    origin = _origin(tmp_path)
    _serve(tmp_path, origin, monkeypatch)
    entry = _entry(tmp_path, origin)
    monkeypatch.setenv("CHANGED_FILES", entry)
    assert gate.main([]) == 1
    out = capsys.readouterr().out
    errors = [line for line in out.splitlines() if line.startswith("::error")]
    assert len(errors) == 1 and f"::error file={entry}::" in errors[0] and "no README.md" in errors[0]


def test_root_readme_only_warns_and_passes(tmp_path, pinned_env, monkeypatch, capsys):
    origin = _origin(tmp_path, root_readme="# root\n")
    _serve(tmp_path, origin, monkeypatch)
    entry = _entry(tmp_path, origin)
    assert gate.validate_entry(entry, str(tmp_path / "work"), core_version="0.23.5") == ""
    out = capsys.readouterr().out
    assert out.count("::warning") == 1 and f"::warning file={entry}::" in out


def test_subdir_readme_present_is_silent(tmp_path, pinned_env, monkeypatch, capsys):
    origin = _origin(tmp_path, subdir_readme="# fixture\n")
    _serve(tmp_path, origin, monkeypatch)
    assert gate.validate_entry(_entry(tmp_path, origin), str(tmp_path / "work"),
                               core_version="0.23.5") == ""
    out = capsys.readouterr().out
    assert "::warning" not in out and "::error" not in out


@pytest.mark.parametrize("subdir_readme", [None, ""])
def test_readme_false_is_exempt_even_with_no_usable_readme(tmp_path, pinned_env, monkeypatch, capsys,
                                                           subdir_readme):
    origin = _origin(tmp_path, subdir_readme=subdir_readme)
    _serve(tmp_path, origin, monkeypatch)
    assert gate.validate_entry(_entry(tmp_path, origin, readme="false"), str(tmp_path / "work"),
                               core_version="0.23.5") == ""
    assert "::warning" not in capsys.readouterr().out
