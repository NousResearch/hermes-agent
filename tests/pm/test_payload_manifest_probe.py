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


def test_a_tree_in_a_home_the_sandbox_no_longer_names_is_not_probed(tmp_path, monkeypatch):
    """The suite's fixtures rebind HOME/Path.home/HERMES_HOME for every test.

    The home guard pins its refusal roots once, before that, and refuses lexically — so the probe
    has to recognise the same home or it goes blind and reads the real ``manifest.json``. The tree
    here is the fleet layout: one level inside a home, under a parent not named ``.hermes``.
    """
    from pm import environments

    account = tmp_path / "account"
    home = account / ".hermes"
    tree = home / "hermes-agent" / ".worktrees" / "t_1234"
    tree.mkdir(parents=True)
    _payload(tree.parent, "t_1234")
    monkeypatch.setattr(environments, "launch_hermes_homes", lambda: (home,))
    sandbox = tmp_path / "sandbox"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: sandbox))
    monkeypatch.setenv("HOME", str(sandbox))
    monkeypatch.setenv("HERMES_HOME", str(sandbox / ".hermes"))

    read: list[Path] = []
    original = Path.read_text

    def recording_read(self, *args, **kwargs):
        read.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", recording_read)
    assert environments.payload_venv(tree) is None
    assert tree.parent / "manifest.json" not in read
    assert tree / "manifest.json" in read  # the tree's own probe still runs


def test_the_launch_homes_are_pinned_before_a_test_can_move_them(tmp_path):
    """A rebind after import must not change which directories count as homes."""
    import json
    import os
    import subprocess
    import sys

    from pm.paths import repo_root

    script = (
        "import json, os\n"
        "import hermes_constants as h\n"
        "before = [str(p) for p in h.launch_hermes_homes()]\n"
        "os.environ['HOME'] = os.environ['HERMES_HOME'] = os.path.join(os.getcwd(), '.nope')\n"
        "after = [str(p) for p in h.launch_hermes_homes()]\n"
        "print(json.dumps([before, after]))\n"
    )
    # A launch environment of its own: the pins must come from the env the process started with.
    env = {key: value for key, value in os.environ.items() if key != "HERMES_HOME"}
    env["HOME"] = str(tmp_path)
    env["PYTHONPATH"] = str(repo_root())
    output = subprocess.run([sys.executable, "-B", "-c", script], cwd=repo_root(), env=env,
                            capture_output=True, text=True, check=True, timeout=300)
    before, after = json.loads(output.stdout)
    assert before == after
    assert before == [str(tmp_path / ".hermes")]  # pinned from the launch HOME, not the rebound one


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
