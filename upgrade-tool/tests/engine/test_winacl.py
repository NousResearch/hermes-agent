"""The ACL operation (owner ruling D4) with an in-memory DACL backend.

The SDDL decisions are pure and tested here directly. The commit, replay and rollback paths run on
any platform against ``Fake``; the real ctypes backend (``winacl.WindowsBackend``) can only be
verified on Windows (see the module docstring of ``hermes_upgrade.engine.winacl``).
"""

from pathlib import Path

import pytest
from driver import Reporter
from test_datum_verification import apply_to

from hermes_upgrade.engine import winacl
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.runner import rollback

SID = "S-1-5-21-1-2-3-1001"
OTHER = "S-1-5-21-1-2-3-1002"
DEFAULT = "D:AI(A;OICIID;FA;;;SY)(A;OICIID;FA;;;BA)"


class Fake(winacl.Backend):
    def __init__(self, fail_on: str | None = None) -> None:
        self.dacls: dict[str, str] = {}
        self.writes: list[str] = []
        self.fail_on = fail_on

    def read(self, path: str) -> str:
        assert Path(path).exists() and not Path(path).is_symlink()
        return self.dacls.get(path, DEFAULT)

    def write(self, path: str, sddl: str) -> None:
        if self.fail_on and path.endswith(self.fail_on):
            raise OSError(5, "access denied", path)
        winacl.parse(sddl)
        self.dacls[path] = sddl
        self.writes.append(path)


@pytest.fixture
def fake():
    backend = Fake()
    winacl.use(backend)
    yield backend
    winacl.use(None)


@pytest.mark.parametrize("sddl,directory,expected", [
    (DEFAULT, True, False),
    (f"D:(A;OICI;FA;;;{SID})", True, True),
    (f"D:AI(A;OICIID;FA;;;{SID.lower()})", True, True),  # inherited counts; SIDs compare case-free
    (f"D:(A;;FA;;;{SID})", True, False),  # a directory needs OI|CI
    (f"D:(A;;FA;;;{SID})", False, True),  # a file needs no flags
    (f"D:(A;OICIIO;FA;;;{SID})", True, False),  # inherit-only does not apply to the entry
    (f"D:(A;OICI;0x1f01ff;;;{SID})", True, True),
    (f"D:(A;OICI;FRFW;;;{SID})", True, False),
    (f"D:(A;OICI;GA;;;{SID})", True, False),  # generic rights are not FILE_ALL_ACCESS
    (f"D:(D;OICI;FA;;;{SID})(A;OICI;FA;;;{OTHER})", True, False),
    ("D:NO_ACCESS_CONTROL", True, False),
])
def test_covers(sddl, directory, expected):
    assert winacl.covers(sddl, SID, directory) is expected


def test_aliases_resolve():
    assert winacl.covers("D:(A;OICI;FA;;;SY)", "S-1-5-18", True)
    assert winacl.covers("D:(A;;FA;;;LA)", SID, False, lambda alias: SID)


def test_granted_appends_one_ace_and_keeps_flags():
    assert winacl.granted("D:PAI(A;;FR;;;BA)", SID, True) == f"D:PAI(A;;FR;;;BA)(A;OICI;FA;;;{SID})"
    assert winacl.granted("D:NO_ACCESS_CONTROL", SID, False) == f"D:(A;;FA;;;{SID})"
    assert winacl.granted("D:PNO_ACCESS_CONTROL", SID, True) == f"D:P(A;OICI;FA;;;{SID})"


GRANTED = f"{DEFAULT}(A;OICI;FA;;;{SID})"


@pytest.mark.parametrize("live,expected", [
    (GRANTED, True),
    (f"{DEFAULT}(A;CIOI;0x1f01ff;;;{SID.lower()})", True),  # the OS's spelling of the same DACL
    ("D:AI(A;OICIID;FA;;;S-1-5-18)(A;OICIID;FA;;;BA)" f"(A;OICI;FA;;;{SID})", True),  # SY = S-1-5-18
    (f"D:AI(A;OICIID;FR;;;SY)(A;OICIID;FA;;;BA)(A;OICI;FA;;;{SID})", False),  # another ACE changed
    (f"{GRANTED}(A;;FR;;;WD)", False),  # an ACE added
    (f"D:AI(A;OICI;FA;;;{SID})(A;OICIID;FA;;;SY)(A;OICIID;FA;;;BA)", False),  # reordered
    (f"D:PAI(A;OICIID;FA;;;SY)(A;OICIID;FA;;;BA)(A;OICI;FA;;;{SID})", False),  # now protected
    (f"D:AI(A;OICIID;FA;;;SY)(A;OICI;FA;;;{SID})", False),  # an ACE removed
    (f"D:AI(A;OICIID;GA;;;SY)(A;OICIID;FA;;;BA)(A;OICI;FA;;;{SID})", False),  # generic != FA
    ("D:(XA;;FR;;;WD;(@User.Department == \"demo\"))", False),
])
def test_same_is_the_whole_dacl_not_one_ace(live, expected):
    # HI-03, fourth review: the replay adopts a covered DACL only when it IS the computed result.
    assert winacl.granted(DEFAULT, SID, True) == GRANTED
    assert not expected or winacl.covers(live, SID, True)
    assert winacl.same(live, GRANTED) is expected
    assert winacl.same(GRANTED, live) is expected


@pytest.mark.parametrize("text,expected", [
    (DEFAULT, True), ("D:NO_ACCESS_CONTROL", True), ("D:PAI", True), ("D:", True),
    (f"D:(A;;FA;;;{SID};)", True),  # an empty seventh field is still one flat ACE
    ('D:(XA;;FR;;;WD;(@User.Department == "demo"))', False),  # conditional ACE: nested parentheses
    ("D:(A;;FA;;;SY)S:(AU;SA;FA;;;WD)", False), ("O:BAD:(A;;FA;;;SY)", False),
])
def test_supported_means_lossless(text, expected):
    # HI-03: only a descriptor the parser renders back unchanged may be edited.
    assert winacl.supported(text) is expected


@pytest.mark.parametrize(
    "text", ["O:BAD:(A;;FA;;;SY)", "D:(A;;FA;;;SY)S:(AU;SA;FA;;;WD)", "D:(XA;;FA;;;SY;(x))"])
def test_unexpected_sddl_is_refused(text):
    with pytest.raises(ValueError):
        winacl.parse(text)


def tree(root: Path) -> None:
    (root / "cron").mkdir(parents=True)
    (root / "cron/jobs.json").write_text("{}")
    (root / "config.yaml").write_text("model: x\n")
    try:
        (root / "linked").symlink_to(root / "cron", target_is_directory=True)
    except OSError:  # Windows without the symlink privilege
        (root / "linked").mkdir()
    (root / "hard").write_text("x")
    (root / "hard2").hardlink_to(root / "hard")


def test_grant_commits_after_renames_and_rolls_back(tmp_path, fake):
    root = tmp_path / "home"
    tree(root)
    fake.dacls[str(root / "cron/jobs.json")] = f"D:(A;;FA;;;{SID})"  # already covered: untouched

    def apply(c):
        c.home.mkdir("skills")
        assert c.home.user_access("skills", SID) is None  # staged: no DACL to read yet
        assert c.home.user_access("cron", SID) is False
        c.home.grant_user_access("", SID, subtree=True)
        c.home.grant_user_access("cron", SID)  # merged into the subtree walk; idempotent

    apply_to(root, apply)
    granted = {Path(p).relative_to(root).as_posix() for p in fake.dacls
               if winacl.covers(fake.dacls[p], SID, Path(p).is_dir())}
    expected = {".", "cron", "cron/jobs.json", "config.yaml", "skills"}  # created dir included
    if not (root / "linked").is_symlink():
        expected.add("linked")  # Windows without the symlink privilege: a plain directory
    assert granted == expected
    assert not any(".upgrade" in p for p in fake.writes)
    assert fake.writes.count(str(root / "cron")) == 1
    assert fake.dacls[str(root)] == DEFAULT + f"(A;OICI;FA;;;{SID})"
    with readonly_views(discover(root)) as (view,):
        assert view.user_access("cron", SID) is True

    rollback(discover(root), reporter=Reporter())
    assert not (root / "skills").exists()
    assert all(fake.dacls[p] == DEFAULT for p in fake.dacls if p != str(root / "cron/jobs.json"))


def test_failed_grant_leaves_that_entry_and_commits(tmp_path, fake):
    # The release warns and goes on (v1.0.2 hermes_cli/hermes_dir_acl.py:200-209).
    root = tmp_path / "home"
    tree(root)
    fake.fail_on = "config.yaml"

    def apply(c):
        c.home.mkdir("skills")
        c.home.grant_user_access("", SID, subtree=True)

    apply_to(root, apply)
    assert (root / "skills").is_dir()
    assert str(root / "config.yaml") not in fake.dacls
    assert winacl.covers(fake.dacls[str(root / "skills")], SID, True)
    rollback(discover(root), reporter=Reporter())  # restores what was written, skips the rest
    assert all(sddl == DEFAULT for sddl in fake.dacls.values())


def test_grant_needs_a_full_sid_and_an_entry(tmp_path, fake):
    root = tmp_path / "home"
    tree(root)

    def apply(c):
        with pytest.raises(ValueError):
            c.home.grant_user_access("", "SY")
        with pytest.raises(FileNotFoundError):
            c.home.grant_user_access("missing", SID)
        if (root / "linked").is_symlink():
            with pytest.raises(ValueError):
                c.home.grant_user_access("linked", SID)

    apply_to(root, apply)
    assert fake.writes == []
