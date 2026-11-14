"""``store_root``'s stamp walk must end at a Hermes home boundary.

The walk exists for a deployment layout: a payload or app bundle stamps ``install-stamp.json``
above its ``<repo>`` tree, and that stamp states the store. A Hermes home is not such a layout.
The default installer checks the tree out AT ``<home>/hermes-agent``, so there the first ancestor
is the home itself, and a fleet worktree sits one level lower still
(``<home>/hermes-agent/.worktrees/<task>``). Those trees are owned by the home's install, whose
source stamp names no ``runtimeDir`` -- the store is the home's ``tools/`` either way -- so
probing above the tree reads Hermes state for no answer. The suite's home guard refuses the stat
lexically, before it could see the stamp is absent (``tests/pm/test_declined_extras.py`` caught
it on ``<repo>/.worktrees/install-stamp.json``).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_constants import get_default_hermes_root


@pytest.fixture()
def sandboxed(tmp_path, monkeypatch):
    """A process launched inside *home* whose environment was later sandboxed -- both stand."""
    home = tmp_path / "account" / ".hermes"
    home.mkdir(parents=True)
    sandbox = tmp_path / "sandbox"
    monkeypatch.setattr("pm.environments.launch_hermes_homes", lambda: (home,))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: sandbox))
    monkeypatch.setenv("HOME", str(sandbox))
    monkeypatch.setenv("HERMES_HOME", str(sandbox / ".hermes"))
    monkeypatch.delenv("HERMES_RUNTIME_DIR", raising=False)
    return home


def _stamp(directory: Path, store: Path, **fields) -> Path:
    """A stamp that names a store, so a read of it is visible in the answer."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "install-stamp.json"
    path.write_text(json.dumps({"runtimeDir": str(store), **fields}), encoding="utf-8")
    return path


def _record_stats(monkeypatch) -> list[Path]:
    probed: list[Path] = []
    original = Path.is_file

    def recording(self):
        probed.append(self)
        return original(self)

    monkeypatch.setattr(Path, "is_file", recording)
    return probed


def test_a_worktree_in_a_home_never_probes_the_checkout_above_it(sandboxed, tmp_path, monkeypatch):
    """The fleet layout: the tree is a worktree of the home's checkout, and nothing above it is read."""
    from pm import environments

    home = sandboxed
    repo = home / "hermes-agent"
    tree = repo / ".worktrees" / "t_1234"
    tree.mkdir(parents=True)
    _stamp(repo, tmp_path / "the-checkouts-store")
    _stamp(home, tmp_path / "a-home-level-store")

    probed = _record_stats(monkeypatch)
    store = environments.store_root(tree)

    assert store == get_default_hermes_root() / "tools"
    assert store != (tmp_path / "the-checkouts-store").resolve()
    assert store != (tmp_path / "a-home-level-store").resolve()
    assert repo / "install-stamp.json" not in probed
    assert home / "install-stamp.json" not in probed
    assert tree / "install-stamp.json" in probed  # the tree's own probe still runs


def test_the_trees_own_stamp_still_wins_inside_a_home(sandboxed, tmp_path, monkeypatch):
    """The home's checkout is stamped at the tree itself: the boundary must not skip it."""
    from pm import environments

    tree = sandboxed / "hermes-agent"
    own = _stamp(tree, tmp_path / "its-own-store")
    _stamp(sandboxed, tmp_path / "a-home-level-store")

    probed = _record_stats(monkeypatch)

    assert environments.store_root(tree) == (tmp_path / "its-own-store").resolve()
    assert own in probed


def test_an_enclosing_payload_outside_a_home_still_resolves(sandboxed, tmp_path, monkeypatch):
    """The layout the walk exists for: a bundle stamps above its tree, outside any home."""
    from pm import environments

    bundle = tmp_path / "dist" / "bundle"
    tree = bundle / "app" / "hermes-agent"
    tree.mkdir(parents=True)
    _stamp(bundle, tmp_path / "bundle-store")

    assert environments.store_root(tree) == (tmp_path / "bundle-store").resolve()
