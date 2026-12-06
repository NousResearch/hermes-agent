"""The pinned-source gate on an entry whose own ``requires_hermes`` excludes the core it validates against.

Linux-only like its plugin-catalog-ci.yml job: the gate runs git and ``hermes plugins validate`` under GNU ``timeout``.
"""

import json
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


def _hermes_reports(tmp_path, *checks, warnings=()):
    """A `hermes` that records its argv and answers `plugins validate` with these (name, ok) checks:
    progress lines first (the dependency sync), then the --json report, exit 1 when any check failed."""
    report = json.dumps({"ok": all(ok for _, ok in checks), "warnings": list(warnings), "isolation": None,
                         "checks": [{"name": n, "ok": ok, "detail": "d"} for n, ok in checks]}, indent=2)
    (tmp_path / "report.json").write_text(report, encoding="utf-8")
    rc = 0 if all(ok for _, ok in checks) else 1
    stub = tmp_path / "bin" / "hermes"
    stub.write_text(f'#!/bin/sh\necho "$*" >> "{tmp_path / "hermes.calls"}"\necho "Installing Python dependencies"\n'
                    f'cat "{tmp_path / "report.json"}"\nexit {rc}\n', encoding="utf-8")
    stub.chmod(0o755)


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    """A pinned plugin repo served at REPO_URL, and a `hermes` that records each call and fails."""
    origin = tmp_path / "origin"
    (origin / "plugin").mkdir(parents=True)
    (origin / "plugin" / "plugin.yaml").write_text("name: fixture\n", encoding="utf-8")
    (origin / "plugin" / "README.md").write_text("# fixture\n", encoding="utf-8")  # README gate: subdir README present
    _git(origin, "init", "-q")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-qm", "x")
    calls = tmp_path / "hermes.calls"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _hermes_reports(tmp_path, ("manifest", True), ("capability probe", False))
    monkeypatch.setenv("PATH", f"{bin_dir}:{Path(sys.executable).parent}:{os.environ['PATH']}")
    monkeypatch.setenv("GITHUB_WORKSPACE", str(ROOT))
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{origin.as_uri()}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", REPO_URL)
    (tmp_path / "work").mkdir()
    return origin, calls


def _entry(tmp_path, origin, requires_hermes):
    entry = tmp_path / "entry.yaml"
    entry.write_text(f"repo: {REPO_URL}\nsha: {_git(origin, 'rev-parse', 'HEAD')}\nsubdir: plugin\n"
                     f"requires_hermes: \"{requires_hermes}\"\n", encoding="utf-8")
    return str(entry)


def test_an_entry_capped_below_this_core_passes_though_it_cannot_load_here_and_says_why(tmp_path, pinned):
    # hermes-tag: pinned code that imports core modules the next release drops, capped below it.
    origin, calls = pinned
    skipped = gate.validate_entry(_entry(tmp_path, origin, ">=0.22.5,<0.23.5"), str(tmp_path / "work"),
                                  core_version="0.23.5")
    assert skipped == "the entry requires hermes >=0.22.5,<0.23.5; this core is 0.23.5"
    assert calls.read_text(encoding="utf-8").startswith("plugins validate --json --install-deps ")


def test_a_capped_entry_shows_the_validate_report_reviewers_read(tmp_path, pinned, capsys):
    # A caution scan passes admission, but its findings are what the reviewer must see in the log.
    origin, _ = pinned
    _hermes_reports(tmp_path, ("security scan", True), ("capability probe", False),
                    warnings=["security scan caution: eval (x.py:3)", "line one\n::error::forged",
                              "inline ::error::forged"])
    gate.validate_entry(_entry(tmp_path, origin, "<0.23.5"), str(tmp_path / "work"), core_version="0.23.5")
    out = capsys.readouterr().out
    assert "⚠ security scan caution: eval (x.py:3)" in out
    assert "✗ capability probe — d" in out
    assert "::error::forged" not in out  # neither at a line start nor inline


@pytest.mark.parametrize("static", ["manifest", "security scan", "core override", "loadable"])
def test_a_capped_entry_still_fails_every_admission_check_that_does_not_load_it(tmp_path, pinned, static):
    origin, _ = pinned
    _hermes_reports(tmp_path, (static, False), ("capability probe", False))
    with pytest.raises(gate.EntryRejected, match=f"hermes plugins validate failed: {static}$"):
        gate.validate_entry(_entry(tmp_path, origin, "<0.23.5"), str(tmp_path / "work"), core_version="0.23.5")


def test_a_capped_entry_without_a_readable_report_fails(tmp_path, pinned):
    origin, _ = pinned
    (tmp_path / "bin" / "hermes").write_text("#!/bin/sh\necho crashed\nexit 1\n", encoding="utf-8")
    with pytest.raises(gate.EntryRejected, match="no readable report"):
        gate.validate_entry(_entry(tmp_path, origin, "<0.23.5"), str(tmp_path / "work"), core_version="0.23.5")


def test_an_entry_that_admits_this_core_must_load_on_it(tmp_path, pinned):
    origin, calls = pinned
    with pytest.raises(gate.EntryRejected, match="hermes plugins validate failed$"):
        gate.validate_entry(_entry(tmp_path, origin, ">=0.22.5,<0.23.6"), str(tmp_path / "work"),
                            core_version="0.23.5")
    assert calls.read_text(encoding="utf-8").startswith("plugins validate --install-deps ")


def test_a_capped_entry_still_passes_every_supply_chain_gate(tmp_path, pinned):
    # Older Hermes installs this pin, so its source is gated as before; only the load may fail.
    origin, _ = pinned
    (origin / "plugin" / "dl.js").write_text("releases/download fs.writeFileSync(", encoding="utf-8")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-qm", "updater")
    _hermes_reports(tmp_path, ("manifest", True))
    with pytest.raises(gate.EntryRejected, match="self-updating code"):
        gate.validate_entry(_entry(tmp_path, origin, "<0.23.5"), str(tmp_path / "work"),
                            core_version="0.23.5")
