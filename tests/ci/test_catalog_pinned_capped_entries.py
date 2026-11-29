"""The pinned-source gate on an entry whose own ``requires_hermes`` excludes the core it validates against.

Linux-only like its plugin-catalog-ci.yml job: the gate runs git and ``hermes plugins validate`` under GNU ``timeout``.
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


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    """A pinned plugin repo served at REPO_URL, and a `hermes` that records each call and fails."""
    origin = tmp_path / "origin"
    (origin / "plugin").mkdir(parents=True)
    (origin / "plugin" / "plugin.yaml").write_text("name: fixture\n", encoding="utf-8")
    _git(origin, "init", "-q")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-qm", "x")
    calls = tmp_path / "hermes.calls"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "hermes").write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\nexit 1\n', encoding="utf-8")
    (bin_dir / "hermes").chmod(0o755)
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


def test_an_entry_capped_below_this_core_is_not_loaded_on_it_and_says_why(tmp_path, pinned):
    # hermes-tag: pinned code that imports core modules the next release drops, capped below it.
    origin, calls = pinned
    skipped = gate.validate_entry(_entry(tmp_path, origin, ">=0.22.5,<0.23.5"), str(tmp_path / "work"),
                                  core_version="0.23.5")
    assert skipped == "the entry requires hermes >=0.22.5,<0.23.5; this core is 0.23.5"
    assert not calls.exists()


def test_an_entry_that_admits_this_core_is_still_validated_on_it(tmp_path, pinned):
    origin, calls = pinned
    with pytest.raises(gate.EntryRejected, match="hermes plugins validate failed"):
        gate.validate_entry(_entry(tmp_path, origin, ">=0.22.5,<0.23.6"), str(tmp_path / "work"),
                            core_version="0.23.5")
    assert calls.read_text(encoding="utf-8").startswith("plugins validate --install-deps ")


def test_a_capped_entry_still_passes_every_supply_chain_gate(tmp_path, pinned):
    # Older Hermes installs this pin, so its source is gated as before; only the load is skipped.
    origin, _ = pinned
    (origin / "plugin" / "dl.js").write_text("releases/download fs.writeFileSync(", encoding="utf-8")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-qm", "updater")
    with pytest.raises(gate.EntryRejected, match="self-updating code"):
        gate.validate_entry(_entry(tmp_path, origin, "<0.23.5"), str(tmp_path / "work"),
                            core_version="0.23.5")
