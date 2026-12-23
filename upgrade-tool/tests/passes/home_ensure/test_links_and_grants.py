"""home-ensure and stock-persona: lexical profile links, link loops and created-directory grants.

HI-05: a profile launched through a link at `profiles/<name>` is the operator's (0.21.1+), and a
link loop at a skeleton path or at SOUL.md is the release's failure or D5 report, never an engine
error that rolls the whole migration back. HI-04: a directory the tool creates is granted on its
own installed DACL even under a covered parent.
"""

import os
import stat
from dataclasses import replace
from pathlib import Path

import pytest
from home_common import apply, machine

from hermes_upgrade.engine import winacl
from hermes_upgrade.lib.writers import WINDOWS

PASS = "home-ensure"
SUBDIRS = ("cron", "sessions", "logs", "logs/curator", "memories", "pairing", "hooks",
           "image_cache", "audio_cache", "skills")
SID = "S-1-5-21-1-2-3-1001"

posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX modes and symlinks")


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def profile(root: Path, name: str) -> Path:
    p = root / "profiles" / name
    p.mkdir(parents=True)
    (p / "config.yaml").write_text("model: x\n")
    return p


@posix_only
@pytest.mark.parametrize(("target", "chmod"), [
    ("0.21.0", True),  # before 0.21.1 links do not count: the release chmods through them
    ("0.21.3", False),
    ("0.21.4", False),  # the link is at the home: operator-owned (config_home.py:15-44)
    ("1.0.2", False),
])
def test_profile_launched_through_a_link_keeps_its_modes(tmp_path, target, chmod):
    root = tmp_path / "home"
    root.mkdir(mode=0o700)
    named = root / "named"
    named.mkdir()
    named.chmod(0o755)
    (named / "config.yaml").write_text("model: x\n")
    (root / "profiles").mkdir()
    (root / "profiles/alias").symlink_to("../named", target_is_directory=True)
    plain = profile(root, "plain")
    plain.chmod(0o755)
    apply(root, target, PASS)
    assert all((named / d).is_dir() for d in SUBDIRS)  # created either way
    assert (mode(named) == 0o700) is chmod
    assert (mode(named / "cron") == 0o700) is chmod
    assert mode(plain) == 0o700 and mode(plain / "cron") == 0o700  # an ordinary sibling


@posix_only
@pytest.mark.parametrize("target", ["0.20.4", "0.21.4"])
def test_skeleton_link_loop_holds_that_profile_only(tmp_path, target):
    root = tmp_path / "home"
    root.mkdir()
    looped = profile(root, "looped")
    (looped / "cron").symlink_to("cron")
    healthy = profile(root, "healthy")
    _, owed = apply(root, target, PASS, owed_ok=True)
    assert [(o.kind, o.home) for o in owed] == [("held", "profile:looped")]
    assert sorted(p.name for p in looped.iterdir()) == ["config.yaml", "cron"]
    assert (looped / "cron").readlink().as_posix() == "cron"
    assert all((healthy / d).is_dir() for d in SUBDIRS)
    assert all((root / d).is_dir() for d in SUBDIRS)


@posix_only
def test_looped_profiles_directory_link_holds_the_profile(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    looped = profile(root, "looped")
    (looped / "logs").symlink_to("logs")
    _, owed = apply(root, "1.0.2", PASS, owed_ok=True)
    assert [(o.kind, o.home) for o in owed] == [("held", "profile:looped")]


@posix_only
@pytest.mark.parametrize(("target", "kind"), [("0.21.3", "damaged"), ("0.21.4", "damaged")])
def test_soul_link_loop_is_reported_not_rolled_back(tmp_path, target, kind):
    # D5: the link stays; 0.21.4+ (which would replace it) and earlier (whose start fails writing
    # through it) are both reported for this home only; other homes still get their SOUL.md.
    root = tmp_path / "home"
    root.mkdir()
    (root / "SOUL.md").symlink_to("SOUL.md")
    other = profile(root, "other")
    _, owed = apply(root, target, "stock-persona", owed_ok=True)
    assert [(o.kind, o.home) for o in owed] == [(kind, "root")]
    assert "SOUL.md" in owed[0].message
    assert (root / "SOUL.md").readlink().as_posix() == "SOUL.md"
    assert (other / "SOUL.md").is_file()


class Fake(winacl.Backend):
    """Committed directories arrive with the stage's descriptor (DEFAULT, no user ACE), as a
    rename keeps it; the home itself already grants the user an inheritable ACE."""

    DEFAULT = "D:AI(A;OICIID;FA;;;SY)"

    def __init__(self, root: Path) -> None:
        self.root = root
        self.dacls = {str(root): winacl.granted(self.DEFAULT, SID, True)}
        self.writes: list[str] = []

    def read(self, path: str) -> str:
        return self.dacls.get(path, self.DEFAULT)

    def write(self, path: str, sddl: str) -> None:
        self.dacls[path] = sddl
        self.writes.append(Path(path).relative_to(self.root).as_posix())


def test_created_directory_is_granted_under_a_covered_parent(tmp_path):
    # HI-04: make_user_dir grants every directory it creates (v0.22.3 hermes_dir_acl.py:407-454);
    # the commit rechecks the installed DACL, which a rename does not take from the new parent.
    root = tmp_path / "home"
    root.mkdir()
    fake = Fake(root)
    winacl.use(fake)
    try:
        m = machine(platform=WINDOWS, family="win32", user_id=SID, windows_elevated=True)
        apply(root, "0.22.3", PASS, m)
        assert sorted(fake.writes) == sorted(SUBDIRS)  # the covered home itself is not rewritten
        assert all(winacl.covers(fake.dacls[str(root / d)], SID, True) for d in SUBDIRS)
        assert apply(root, "0.22.3", PASS, m)[0] == [True]  # the first run left nothing owed
    finally:
        winacl.use(None)


def test_created_directory_already_covered_is_not_rewritten(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    fake = Fake(root)
    fake.DEFAULT = winacl.granted(Fake.DEFAULT, SID, True)  # the stage inherited the ACE
    winacl.use(fake)
    try:
        m = machine(platform=WINDOWS, family="win32", user_id=SID, windows_elevated=True)
        apply(root, "0.22.3", PASS, replace(m))
        assert fake.writes == []
    finally:
        winacl.use(None)
