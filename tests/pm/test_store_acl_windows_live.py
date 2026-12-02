"""Live Windows ACLs on a published PM store entry (#122935, #126860).

``tempfile.mkdtemp`` gives the staging folder a protected owner-only DACL (Python >= 3.12.4)
and publishing renames the staged tree out with it. An elevated session's
folder owner is BUILTIN\\Administrators: the entry then denies the same user's non-elevated
processes (a logon task, a double-clicked Desktop). The kernel's AccessCheck against a
standard-user token decides here, no model.
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest

from pm.lock import Facts
from tests.pm.test_pm_core import pm_env as pm_env  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
from tests.pm._fixtures import served as served  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


@contextmanager
def _created_objects_owned_by_administrators():
    """What a UAC-elevated token does by default: new files are owned by BUILTIN\\Administrators,
    so OWNER RIGHTS no longer stands for the user, and a file that inherits nothing gets the
    token's default DACL (SYSTEM and Administrators only). CI runners may set the owner policy to
    "object creator" and run with UAC off (a default DACL naming the user), which would hide the bug."""
    import win32api
    import win32security

    token = win32security.OpenProcessToken(
        win32api.GetCurrentProcess(), win32security.TOKEN_ADJUST_DEFAULT | win32security.TOKEN_QUERY)
    before = win32security.GetTokenInformation(token, win32security.TokenOwner)
    default_before = win32security.GetTokenInformation(token, win32security.TokenDefaultDacl)
    elevated_default = win32security.ACL()
    for sid in ("S-1-5-32-544", "S-1-5-18"):
        elevated_default.AddAccessAllowedAce(win32security.ACL_REVISION, 0x10000000,  # GENERIC_ALL
                                             win32security.ConvertStringSidToSid(sid))
    win32security.SetTokenInformation(token, win32security.TokenOwner,
                                      win32security.ConvertStringSidToSid("S-1-5-32-544"))
    win32security.SetTokenInformation(token, win32security.TokenDefaultDacl, elevated_default)
    try:
        yield
    finally:
        win32security.SetTokenInformation(token, win32security.TokenDefaultDacl, default_before)
        win32security.SetTokenInformation(token, win32security.TokenOwner, before)


@pytest.mark.platforms("windows")
def test_installed_entry_stays_usable_by_a_standard_user_token(pm_env):
    from hermes_dir_acl import grant_user_access, process_is_elevated
    from pm.install import ensure
    from tests.e2e.core.windows_update.test_paths_and_acls import standard_user_access

    if not process_is_elevated():
        pytest.skip("an elevated publisher is the failure; this session is not elevated")
    _, runtime, *_ = pm_env
    runtime.mkdir(parents=True)
    # %LOCALAPPDATA%\hermes\tools grants the user by inheritance; pytest's private basetemp does not.
    assert grant_user_access(runtime, elevated=True)
    assert standard_user_access([runtime]) == {runtime: ""}

    with _created_objects_owned_by_administrators():
        ensure("faketool", base_env={})

    entry = runtime / Facts(runtime / "facts.json").get("faketool")["entry"]
    paths = [entry, entry / "bin", entry / "bin" / "faketool"]
    assert standard_user_access(paths) == dict.fromkeys(paths, "")


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("inherited_below", [(), ("S-1-3-4",)], ids=["nothing-inherits", "owner-rights-inherits"])
def test_a_store_root_granting_this_folder_only_still_yields_usable_entries(pm_env, inherited_below):
    """A hand-secured store root that grants the user only the folder itself must not leave the
    staging folder deny-all (nothing inherits) or owner-only (OWNER RIGHTS inherits, and the
    elevated owner is Administrators): the user's entries stay usable by the user."""
    import subprocess

    import win32api
    import win32security
    from hermes_dir_acl import process_is_elevated
    from pm.install import ensure
    from tests.e2e.core.windows_update.test_paths_and_acls import standard_user_access

    if not process_is_elevated():
        pytest.skip("an elevated publisher is the failure; this session is not elevated")
    _, runtime, *_ = pm_env
    runtime.mkdir(parents=True)
    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_QUERY)
    user = win32security.GetTokenInformation(token, win32security.TokenUser)[0]
    dacl = win32security.ACL()
    # Flags 0: each grant covers the root folder itself and nothing created below it.
    for sid in (user, *map(win32security.ConvertStringSidToSid, ("S-1-5-18", "S-1-5-32-544"))):
        dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION, 0, 0x001F01FF, sid)  # FILE_ALL_ACCESS
    for sid in inherited_below:
        dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION, win32security.OBJECT_INHERIT_ACE
                                   | win32security.CONTAINER_INHERIT_ACE, 0x001F01FF,
                                   win32security.ConvertStringSidToSid(sid))
    win32security.SetNamedSecurityInfo(str(runtime), win32security.SE_FILE_OBJECT,
                                       win32security.DACL_SECURITY_INFORMATION
                                       | win32security.PROTECTED_DACL_SECURITY_INFORMATION, None, None, dacl, None)
    assert standard_user_access([runtime]) == {runtime: ""}

    with _created_objects_owned_by_administrators():
        ensure("faketool", base_env={})

    entry = runtime / Facts(runtime / "facts.json").get("faketool")["entry"]
    paths = [runtime, entry, entry / "bin", entry / "bin" / "faketool"]
    acls = {p: subprocess.run(["icacls", str(p)], capture_output=True, text=True, encoding="oem",
                          errors="replace", check=False).stdout for p in paths}
    assert standard_user_access(paths) == dict.fromkeys(paths, ""), acls


def _protected_root(runtime, entries) -> None:
    """Give *runtime* a protected DACL of ``(sid, inherit flags, mask)`` *entries*."""
    import win32security

    dacl = win32security.ACL()
    for sid, flags, mask in entries:
        dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION, flags, mask, sid)
    win32security.SetNamedSecurityInfo(str(runtime), win32security.SE_FILE_OBJECT,
                                       win32security.DACL_SECURITY_INFORMATION
                                       | win32security.PROTECTED_DACL_SECURITY_INFORMATION, None, None, dacl, None)


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("user_grant", ["group-read-execute-inherits", "folders-only-inherit",
                                        "first-level-only-write"])
def test_staged_entries_get_the_root_users_access_level_and_reach_every_file(pm_env, user_grant):
    """The kernel, not the root's entry flags, decides whether the user needs an explicit grant:
    a user who inherits read+execute through BUILTIN\\Users keeps exactly that (no full control
    on the tree), and a grant that reaches folders but no file still leaves the tools runnable."""
    import win32api
    import win32security
    from hermes_dir_acl import process_is_elevated
    from pm.install import ensure
    from tests.e2e.core.windows_update.test_paths_and_acls import standard_user_access

    if not process_is_elevated():
        pytest.skip("an elevated publisher is the failure; this session is not elevated")
    _, runtime, *_ = pm_env
    runtime.mkdir(parents=True)
    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_QUERY)
    user = win32security.GetTokenInformation(token, win32security.TokenUser)[0]
    system, admins, users = map(win32security.ConvertStringSidToSid, ("S-1-5-18", "S-1-5-32-544", "S-1-5-32-545"))
    inherit = win32security.OBJECT_INHERIT_ACE | win32security.CONTAINER_INHERIT_ACE
    entries = [(system, inherit, 0x001F01FF), (admins, inherit, 0x001F01FF)]
    if user_grant == "group-read-execute-inherits":
        entries += [(user, 0, 0x001F01FF), (users, inherit, 0x001200A9)]
    elif user_grant == "folders-only-inherit":
        entries += [(user, win32security.CONTAINER_INHERIT_ACE, 0x001F01FF)]
    else:  # write reaches the staging folder, not the entry folders staged inside it
        entries = [(system, 0, 0x001F01FF), (admins, 0, 0x001F01FF), (users, inherit, 0x001200A9),
                   (user, win32security.CONTAINER_INHERIT_ACE | win32security.NO_PROPAGATE_INHERIT_ACE, 0x001F01FF)]
    _protected_root(runtime, entries)
    assert standard_user_access([runtime]) == {runtime: ""}

    with _created_objects_owned_by_administrators():
        ensure("faketool", base_env={})

    entry = runtime / Facts(runtime / "facts.json").get("faketool")["entry"]
    paths = [entry, entry / "bin", entry / "bin" / "faketool"]
    assert standard_user_access(paths) == dict.fromkeys(paths, "")
    if user_grant == "group-read-execute-inherits":
        dacl = win32security.GetNamedSecurityInfo(str(entry / "bin" / "faketool"), win32security.SE_FILE_OBJECT,
                                                  win32security.DACL_SECURITY_INFORMATION).GetSecurityDescriptorDacl()
        user_grants = [dacl.GetAce(i) for i in range(dacl.GetAceCount()) if dacl.GetAce(i)[2] == user]
        assert user_grants == [], user_grants



@contextmanager
def _as_this_user_without_elevation():
    """Run this thread's file calls with the token the same user's non-elevated processes get:
    Administrators deny-only, no privileges beyond change-notify, medium integrity."""
    import win32api
    import win32security

    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_ALL_ACCESS)
    admins = win32security.ConvertStringSidToSid("S-1-5-32-544")
    restricted = win32security.CreateRestrictedToken(token, win32security.DISABLE_MAX_PRIVILEGE,
                                                      ((admins, 0),), None, None)
    filtered = win32security.DuplicateTokenEx(restricted, win32security.SecurityImpersonation,
                                              win32security.TOKEN_ALL_ACCESS, win32security.TokenImpersonation)
    medium = win32security.ConvertStringSidToSid("S-1-16-8192")
    win32security.SetTokenInformation(filtered, win32security.TokenIntegrityLevel,
                                      (medium, win32security.SE_GROUP_INTEGRITY))
    win32security.ImpersonateLoggedOnUser(filtered)
    try:
        yield
    finally:
        win32security.RevertToSelf()


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("left_behind", [False, True], ids=["entry", "interrupted-install"])
def test_an_entry_an_elevated_install_left_admin_only_names_the_command_that_gives_it_back(
        pm_env, monkeypatch, left_behind):
    """#126860: an older elevated install left a tools entry owned by Administrators with no entry
    for the user (alone, or beside the ``.previous-*`` an interrupted install left). The same user's
    next non-elevated install must stop on a message that names the one command restoring it, and
    running that command in PowerShell (elevated) must unblock the install."""
    import shutil
    import subprocess

    import win32security
    from hermes_dir_acl import grant_user_access, process_is_elevated
    from pm.install import ensure
    from pm.package import InstallError

    if not process_is_elevated():
        pytest.skip("leaving an entry Administrators-only needs an elevated session")
    _, runtime, *_ = pm_env
    # PowerShell expands `$x` and the backtick inside double quotes, and ends a single-quoted
    # literal at either apostrophe: a real profile folder can be named O’Neil.
    runtime = runtime.parent / "tools $x `y O'Neil O\u2019Neil"
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(runtime))
    runtime.mkdir(parents=True)
    assert grant_user_access(runtime, elevated=True)
    ensure("faketool", base_env={})
    entry = runtime / Facts(runtime / "facts.json").get("faketool")["entry"]
    if left_behind:
        shutil.copytree(entry, runtime / f".previous-{entry.name}")
    inherit = win32security.OBJECT_INHERIT_ACE | win32security.CONTAINER_INHERIT_ACE
    admin_only = win32security.ACL()
    for sid in ("S-1-5-18", "S-1-5-32-544", "S-1-3-4"):  # SYSTEM, Administrators, OWNER RIGHTS
        admin_only.AddAccessAllowedAceEx(win32security.ACL_REVISION, inherit, 0x001F01FF,
                                         win32security.ConvertStringSidToSid(sid))
    win32security.SetNamedSecurityInfo(
        str(entry), win32security.SE_FILE_OBJECT,
        win32security.OWNER_SECURITY_INFORMATION | win32security.DACL_SECURITY_INFORMATION
        | win32security.PROTECTED_DACL_SECURITY_INFORMATION,
        win32security.ConvertStringSidToSid("S-1-5-32-544"), None, admin_only, None)
    try:
        with _as_this_user_without_elevation(), pytest.raises(Exception) as refused:
            ensure("faketool", base_env={}, explicit=True)
        assert isinstance(refused.value, InstallError), repr(refused.value)
        remedy = refused.value.remedy
        assert "run: icacls '" in remedy and "' /reset /t /c /q (" in remedy, str(refused.value)
        fix = remedy.split("run: ", 1)[1].split(" (it gives", 1)[0]
        ran = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", fix],
                             capture_output=True, stdin=subprocess.DEVNULL, check=False)
        assert ran.returncode == 0, (fix, ran.stdout.decode(errors="replace"), ran.stderr.decode(errors="replace"))
        with _as_this_user_without_elevation():
            ensure("faketool", base_env={}, explicit=True)
    finally:
        subprocess.run(["icacls", str(entry), "/reset", "/t", "/c", "/q"], capture_output=True, check=False)
