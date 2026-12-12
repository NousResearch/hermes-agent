"""pm.filesystem.inherit_parent_acl on real Windows ACLs (the publication-level case is in test_worker_publication)."""
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from pm.filesystem import inherit_parent_acl, staging_dir
from tests.pm._fixtures import windows_account


def _entries(path: Path) -> list[str]:
    out = subprocess.run(["icacls", str(path)], capture_output=True, text=True, encoding="oem",
                         errors="replace", check=True).stdout
    return [line.replace(str(path), "").strip() for line in out.splitlines() if ":(" in line]


@pytest.mark.platforms("windows")
def test_a_tree_moved_out_of_a_temporary_directory_inherits_from_its_new_parent(tmp_path):
    parent = tmp_path / "plugins"
    parent.mkdir()
    subprocess.run(["icacls", str(parent), "/grant", "*S-1-5-32-545:(OI)(CI)(RX)"], check=True, capture_output=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        staged = Path(tmp) / "plugin"
        (staged / "pkg").mkdir(parents=True)
        (staged / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
        # An explicit entry inside the tree is the owner's choice and must survive.
        subprocess.run(["icacls", str(staged / "pkg" / "mod.py"), "/grant", "*S-1-5-32-546:(R)"],
                       check=True, capture_output=True)
        target = parent / "example"
        os.replace(staged, target)
    assert not any("(I)" in line for line in _entries(target))  # the staging folder's protected DACL moved

    assert inherit_parent_acl(target) is True

    assert all("(I)" in line for line in _entries(target)), _entries(target)
    users, guests = windows_account("S-1-5-32-545"), windows_account("S-1-5-32-546")
    for path in (target, target / "pkg", target / "pkg" / "mod.py"):
        assert any(line.startswith(f"{users}:(I)") for line in _entries(path)), (path, _entries(path))
    assert any(line.startswith(f"{guests}:(R)") for line in _entries(target / "pkg" / "mod.py"))


def test_never_raises(tmp_path):
    assert inherit_parent_acl(tmp_path / "missing") is False


@pytest.mark.platforms("windows")
def test_a_tree_its_parent_passes_read_execute_to_is_never_made_writable(tmp_path):
    """Checking the tree needs no write into it: a parent whose group grant is full control on the
    folder only and read+execute below leaves a read-only tree read-only, with no explicit entry."""
    import win32api
    import win32security
    from tests.e2e.core.windows_update.test_paths_and_acls import standard_user_access

    parent, inherit = tmp_path / "plugins", win32security.OBJECT_INHERIT_ACE | win32security.CONTAINER_INHERIT_ACE
    tree = parent / "example"
    (tree / "pkg").mkdir(parents=True)
    (tree / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_QUERY)
    user = win32security.GetTokenInformation(token, win32security.TokenUser)[0]
    system, admins, users = map(win32security.ConvertStringSidToSid, ("S-1-5-18", "S-1-5-32-544", "S-1-5-32-545"))

    def protect(entries):
        dacl = win32security.ACL()
        for sid, flags, mask in entries:
            dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION, flags, mask, sid)
        win32security.SetNamedSecurityInfo(str(parent), win32security.SE_FILE_OBJECT,
                                           win32security.DACL_SECURITY_INFORMATION
                                           | win32security.PROTECTED_DACL_SECURITY_INFORMATION, None, None, dacl, None)

    protect([(users, 0, 0x001F01FF), (users, inherit | win32security.INHERIT_ONLY_ACE, 0x001200A9),
             (system, 0, 0x001F01FF), (admins, 0, 0x001F01FF)])
    try:
        assert inherit_parent_acl(tree) is True

        dacl = win32security.GetNamedSecurityInfo(str(tree), win32security.SE_FILE_OBJECT,
                                                  win32security.DACL_SECURITY_INFORMATION).GetSecurityDescriptorDacl()
        explicit = [dacl.GetAce(i) for i in range(dacl.GetAceCount())
                    if not dacl.GetAce(i)[0][1] & win32security.INHERITED_ACE]
        assert explicit == [], explicit
        assert standard_user_access([tree / "pkg" / "mod.py"]) == {tree / "pkg" / "mod.py": ""}
    finally:
        protect([(sid, inherit, 0x001F01FF) for sid in (user, system, admins)])


@pytest.mark.platforms("any")
def test_a_staging_dir_lives_under_its_parent_and_is_removed(tmp_path):
    parent = tmp_path / "plugins"
    parent.mkdir()

    with staging_dir(parent, ".update-") as staged:
        assert staged.parent == parent
        assert staged.name.startswith(".update-")
        (staged / "plugin").mkdir()

    assert list(parent.iterdir()) == []


@pytest.mark.platforms("windows")
def test_a_staging_dir_is_built_under_its_parents_entries(tmp_path):
    """What the store's staging does by hand (#122935): mkdtemp's protected owner-only DACL (Python
    >= 3.12.4) must not be the one a tree staged below this folder is built under."""
    parent = tmp_path / "plugins"
    parent.mkdir()
    subprocess.run(["icacls", str(parent), "/grant", "*S-1-5-32-545:(OI)(CI)(RX)"], check=True, capture_output=True)

    with staging_dir(parent, ".update-") as staged:
        (staged / "plugin").mkdir()
        (staged / "plugin" / "mod.py").write_text("x = 1\n", encoding="utf-8")

        assert all("(I)" in line for line in _entries(staged)), _entries(staged)
        users = windows_account("S-1-5-32-545")
        for path in (staged, staged / "plugin", staged / "plugin" / "mod.py"):
            assert any(line.startswith(f"{users}:(I)") for line in _entries(path)), (path, _entries(path))
