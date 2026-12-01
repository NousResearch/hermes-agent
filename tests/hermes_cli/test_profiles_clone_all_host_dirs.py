"""``hermes profile create --clone-all`` from the default profile must survive the host's own trees.

Regression for #91850. On Hermes Cloud the Hermes root (``/opt/data``) is also a volume root: it
holds the filesystem's ``lost+found/`` (root, 0700) and Portal's ``portal-recovery/`` snapshot
(root:root 0640). The agent runs unprivileged, so copying either aborted the whole clone with
``[Errno 13] Permission denied``. Tests run unprivileged too, so ``chmod 0`` reproduces EACCES.
"""
import os
from pathlib import Path

import pytest

from hermes_cli.profiles import create_profile

pytestmark = pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root bypasses chmod 0")


@pytest.fixture
def hermes_root(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text("model: test\n", encoding="utf-8")
    (root / "SOUL.md").write_text("soul\n", encoding="utf-8")
    return root


def _write(path: Path, text: str = "user content\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.platforms("posix")
def test_clone_all_skips_an_unreadable_portal_recovery_at_the_hermes_root_only(hermes_root):
    snapshot = _write(hermes_root / "portal-recovery/snapshots/last-ready/config.yaml", "x: 1\n")
    nested = _write(hermes_root / "skills/demo/portal-recovery/notes.md")
    snapshot.chmod(0)
    try:
        clone = create_profile("luna", clone_from="default", clone_all=True, no_alias=True, seed_model=False)
    finally:
        snapshot.chmod(0o600)

    assert not (clone / "portal-recovery").exists()
    assert (clone / "SOUL.md").read_text(encoding="utf-8") == "soul\n"
    # Only the Hermes root's folder belongs to the host; a skill's same-named folder is user data.
    assert (clone / "skills/demo/portal-recovery/notes.md").read_text(encoding="utf-8") == nested.read_text(encoding="utf-8")


@pytest.mark.platforms("posix")
def test_clone_all_skips_an_unlistable_lost_and_found_at_the_hermes_root_only(hermes_root):
    lost = hermes_root / "lost+found"
    _write(lost / "#1234")
    _write(hermes_root / "profiles/work/config.yaml", "model: test\n")
    _write(hermes_root / "profiles/work/lost+found/notes.md")
    lost.chmod(0)
    try:
        clone = create_profile("luna", clone_from="default", clone_all=True, no_alias=True, seed_model=False)
    finally:
        lost.chmod(0o700)

    assert not (clone / "lost+found").exists()
    assert (clone / "config.yaml").is_file()
    # A named profile's root is not the Hermes root: cloning from it keeps a same-named folder.
    from_work = create_profile("sol", clone_from="work", clone_all=True, no_alias=True, seed_model=False)
    assert (from_work / "lost+found/notes.md").read_text(encoding="utf-8") == "user content\n"
