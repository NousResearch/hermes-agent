"""The "is this tree a sealed payload?" probe must stay off the Hermes home.

A payload root carries ``manifest.json`` beside its ``<repo>`` tree, so every install asks the
parent directory whether such a manifest names this tree. The default source installer puts the
tree AT ``$HERMES_HOME/hermes-agent``, which makes that "payload root" the home itself — a tree
that sits inside a Hermes home is never a payload's repo, and reading ``<home>/manifest.json`` is
reading Hermes state (the suite's home guard refuses it, lexically, before it could see the file
is absent).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def _payload(root: Path, repo: str, **fields) -> Path:
    """Write a well-formed manifest at *root* naming *repo* — the launch contract of a sealed tree."""
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"repo": repo, "venv": "venv", "store": "tools",
                "runtime": {"commands": {"hermes": "bin/hermes"}}, **fields}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_a_home_manifest_naming_the_tree_is_never_read(tmp_path, monkeypatch):
    """A manifest at the home would answer "yes, a payload" — the point is that it is not asked."""
    from pm.environments import payload_venv

    home = tmp_path / "home" / ".hermes"
    tree = home / "hermes-agent"
    tree.mkdir(parents=True)
    _payload(home, "hermes-agent")
    monkeypatch.setenv("HERMES_HOME", str(home))

    read: list[Path] = []
    original = Path.read_text

    def recording_read(self, *args, **kwargs):
        read.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", recording_read)
    assert payload_venv(tree) is None
    assert home / "manifest.json" not in read
    assert tree / "manifest.json" in read  # the tree's own probe still runs


def test_the_tree_itself_is_still_the_payload_root_in_place(tmp_path, monkeypatch):
    """Docker assembles ``repo: "."``: manifest and tree in one directory — that still resolves."""
    from pm.environments import payload_venv

    root = _payload(tmp_path / "image", ".")
    (root / "venv").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "elsewhere"))
    assert payload_venv(root) == (root / "venv").resolve()


def test_a_payload_beside_its_repo_tree_still_resolves(tmp_path, monkeypatch):
    """The deployment layout the beside-the-tree probe exists for is untouched."""
    from pm import environments

    payload = _payload(tmp_path / "dist" / "payload", "hermes-agent")
    tree = payload / "hermes-agent"
    tree.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "unrelated-home"))

    assert environments.payload_venv(tree) == (payload / "venv").resolve()
    assert environments.payload_command_dir(tree) == (payload / "bin").resolve()
    assert environments.store_root(tree) == (payload / "tools").resolve()


@pytest.mark.parametrize("name", ["hermes-agent", "checkout"])
def test_a_tree_inside_a_custom_home_root_is_not_a_payload_repo(tmp_path, monkeypatch, name):
    """A custom root (Docker's ``/opt/data``) has no ``.hermes`` name to give it away."""
    from pm.environments import payload_venv

    home = tmp_path / "data"
    tree = home / name
    tree.mkdir(parents=True)
    _payload(home, name)
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert payload_venv(tree) is None


def test_the_native_home_is_recognised_while_hermes_home_is_sandboxed(tmp_path, monkeypatch):
    """The suite's own layout: HERMES_HOME points at a fixture home, the checkout is in the real one."""
    from pm.environments import _inside_hermes_home

    account = tmp_path / "account"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: account))
    monkeypatch.setenv("HOME", str(account))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "fixture-home"))

    assert _inside_hermes_home(account / ".hermes")
    assert _inside_hermes_home(account / ".hermes" / "hermes-agent")
    assert _inside_hermes_home(account / ".hermes" / "profiles" / "client" / "hermes-agent")
    assert not _inside_hermes_home(Path(tmp_path / "code"))
    assert not _inside_hermes_home(Path("/opt/hermes"))


def test_a_tree_beside_a_directory_merely_named_hermes_is_still_probed(tmp_path, monkeypatch):
    """Only the home itself is skipped: a payload root may sit next to an unrelated ``hermes``."""
    from pm.environments import payload_venv

    payload = _payload(tmp_path / "deploy" / "hermes", "hermes-agent")
    tree = payload / "hermes-agent"
    tree.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "unrelated-home"))
    assert payload_venv(tree) == (payload / "venv").resolve()
