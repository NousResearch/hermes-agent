"""Live Windows ACLs on a published ``hermes.exe``.

The launcher is staged in a ``tempfile`` folder, whose private DACL moves out with the file. Published
by an elevated install, it then denied the same user's normal processes: ``hermes`` failed with
"Access is denied" and Desktop offered to install Hermes again.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.pm.test_store_acl_windows_live import _created_objects_owned_by_administrators, _protected_root

pytestmark = pytest.mark.platforms("windows")


@pytest.fixture
def publish(tmp_path):
    from hermes_cli._launchers import mint_launcher
    from hermes_dir_acl import grant_user_access, process_is_elevated

    if not process_is_elevated():
        pytest.skip("an elevated publisher is the failure; this session is not elevated")
    commands = tmp_path / "bin"
    commands.mkdir()
    # %LOCALAPPDATA%\hermes\bin grants the user by inheritance; pytest's private basetemp does not.
    assert grant_user_access(commands, elevated=True)

    def run(*, default_dacl_names_user: bool = False) -> Path:
        with _created_objects_owned_by_administrators(), _without_ssh_privileges():
            if default_dacl_names_user:
                _let_the_user_into_the_default_dacl()
            exe = mint_launcher("hermes", tmp_path, commands, Path(sys.base_prefix) / "python.exe", None)
        assert exe == commands / "hermes.exe"
        return exe

    return run


@contextmanager
def _without_ssh_privileges():
    """An elevated installer holds these disabled. Windows' SSH server and CI services enable them,
    and with them a rename ignores the access rules."""
    import win32api
    import win32security

    token = win32security.OpenProcessToken(
        win32api.GetCurrentProcess(), win32security.TOKEN_ADJUST_PRIVILEGES | win32security.TOKEN_QUERY)
    names = (win32security.SE_BACKUP_NAME, win32security.SE_RESTORE_NAME, win32security.SE_TAKE_OWNERSHIP_NAME)
    before = win32security.AdjustTokenPrivileges(
        token, False, [(win32security.LookupPrivilegeValue(None, name), 0) for name in names])
    try:
        yield
    finally:
        win32security.AdjustTokenPrivileges(token, False, before)


def _let_the_user_into_the_default_dacl() -> None:
    """The token of an administrator with UAC off; the enclosing context manager restores it."""
    import win32api
    import win32security

    token = win32security.OpenProcessToken(
        win32api.GetCurrentProcess(), win32security.TOKEN_ADJUST_DEFAULT | win32security.TOKEN_QUERY)
    dacl = win32security.GetTokenInformation(token, win32security.TokenDefaultDacl)
    user = win32security.GetTokenInformation(token, win32security.TokenUser)[0]
    dacl.AddAccessAllowedAce(win32security.ACL_REVISION, 0x10000000, user)  # GENERIC_ALL
    win32security.SetTokenInformation(token, win32security.TokenDefaultDacl, dacl)


def _access(exe: Path) -> str:
    from tests.e2e.core.windows_update.test_paths_and_acls import standard_user_access

    return standard_user_access([exe])[exe]


def test_an_elevated_publish_leaves_a_command_the_user_can_run(publish):
    assert _access(publish()) == ""


def _leave_admin_only(exe: Path) -> None:
    """What an elevated install before this fix left behind."""
    import win32security

    admins = win32security.ConvertStringSidToSid("S-1-5-32-544")
    _protected_root(exe, [(win32security.ConvertStringSidToSid(sid), 0, 0x001F01FF)
                          for sid in ("S-1-5-18", "S-1-5-32-544", "S-1-3-4")])
    win32security.SetNamedSecurityInfo(str(exe), win32security.SE_FILE_OBJECT,
                                       win32security.OWNER_SECURITY_INFORMATION, admins, None, None, None)
    assert _access(exe) != ""


def test_publishing_again_replaces_an_identical_command_the_user_cannot_run(publish):
    exe = publish()
    usable = exe.stat()
    assert publish().stat().st_ino == usable.st_ino  # a working launcher is left alone

    _leave_admin_only(exe)

    assert _access(publish()) == ""
    assert exe.stat().st_ino != usable.st_ino


def test_a_later_update_without_elevation_can_replace_the_command(publish, tmp_path):
    import win32security
    from tests.e2e.core.windows_update._tokens import standard_user_access

    system, admins, users = map(win32security.ConvertStringSidToSid, ("S-1-5-18", "S-1-5-32-544", "S-1-5-32-545"))
    inherit = win32security.OBJECT_INHERIT_ACE | win32security.CONTAINER_INHERIT_ACE
    # Modify, the default on a second drive, has no right to delete another owner's files in the folder.
    _protected_root(tmp_path / "bin", [(system, inherit, 0x001F01FF), (admins, inherit, 0x001F01FF),
                                       (users, inherit, 0x001301BF)])
    exe = publish()
    delete, file_write_data = 0x00010000, 0x2
    assert standard_user_access([exe], delete)[exe] == ""
    assert standard_user_access([exe], file_write_data)[exe] != ""


def test_an_unusable_command_is_replaced_without_distlib(publish, monkeypatch):
    from hermes_cli import _launchers

    exe = publish()
    _leave_admin_only(exe)
    monkeypatch.setattr(_launchers, "_load_script_maker", lambda: None)
    monkeypatch.setattr(_launchers, "_store_script_maker", lambda python: None)

    assert _access(publish()) == ""


def test_an_unusable_command_stays_published_when_its_folder_takes_no_new_file(publish, monkeypatch):
    import tempfile

    from hermes_cli import _launchers

    exe = publish()
    _leave_admin_only(exe)
    monkeypatch.setattr(_launchers, "_load_script_maker", lambda: None)
    monkeypatch.setattr(_launchers, "_store_script_maker", lambda python: None)

    def refuse(*_args, **_kwargs):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(tempfile, "mkdtemp", refuse)
    assert publish() == exe


@pytest.mark.parametrize("default_dacl_names_user", [False, True], ids=["uac", "uac-off"])
@pytest.mark.parametrize("folder_grants", [
    "user-by-inheritance", "user-on-the-folder-only", "user-may-only-list-and-enter",
    "installer-cannot-delete-new-files"])
def test_a_folder_the_user_can_only_read_gets_a_command_they_can_run_but_not_change(
        publish, tmp_path, folder_grants, default_dacl_names_user):
    import win32security
    from tests.e2e.core.windows_update._tokens import standard_user_access

    system, admins, users = map(win32security.ConvertStringSidToSid, ("S-1-5-18", "S-1-5-32-544", "S-1-5-32-545"))
    inherit = win32security.OBJECT_INHERIT_ACE | win32security.CONTAINER_INHERIT_ACE
    full, modify, read_execute = 0x001F01FF, 0x001301BF, 0x001200A9
    commands = tmp_path / "bin"
    _protected_root(commands, {
        "user-by-inheritance": [(system, 0, full), (admins, 0, full), (users, inherit, read_execute)],
        "user-on-the-folder-only": [(system, inherit, full), (admins, inherit, full), (users, 0, read_execute)],
        "user-may-only-list-and-enter": [(system, inherit, full), (admins, inherit, full), (users, 0, 0x001200A1)],
        "installer-cannot-delete-new-files": [(system, 0, full), (admins, 0, modify), (users, inherit, read_execute)],
    }[folder_grants])
    try:
        exe = publish(default_dacl_names_user=default_dacl_names_user)
        assert _access(exe) == ""
        file_write_data, delete = 0x2, 0x00010000
        assert standard_user_access([exe], file_write_data)[exe] != ""
        assert standard_user_access([exe], delete)[exe] != ""
        first = exe.stat().st_ino
        assert publish().stat().st_ino == first  # usable: not republished every time
        assert [entry.name for entry in commands.iterdir()] == ["hermes.exe"]
    finally:
        _protected_root(commands, [(sid, inherit, 0x001F01FF) for sid in (system, admins)])
