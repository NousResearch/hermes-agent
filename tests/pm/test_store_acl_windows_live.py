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
def test_a_store_root_granting_this_folder_only_still_yields_usable_entries(pm_env):
    """A hand-secured store root whose entries do not inherit leaves nothing to inherit: the
    staging folder must still end up with the root's access, not an empty deny-all DACL."""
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
    user = win32security.ConvertSidToStringSid(win32security.GetTokenInformation(token, win32security.TokenUser)[0])
    # (F) with no (OI)/(CI): each grant covers the root folder itself and nothing created below it.
    subprocess.run(["icacls", str(runtime), "/inheritance:r", "/grant:r",
                    f"*{user}:(F)", "*S-1-5-18:(F)", "*S-1-5-32-544:(F)"], check=True, capture_output=True)
    assert standard_user_access([runtime]) == {runtime: ""}

    with _created_objects_owned_by_administrators():
        ensure("faketool", base_env={})

    entry = runtime / Facts(runtime / "facts.json").get("faketool")["entry"]
    paths = [entry, entry / "bin", entry / "bin" / "faketool"]
    acls = {p: subprocess.run(["icacls", str(p)], capture_output=True, text=True, check=False).stdout
            for p in paths}
    assert standard_user_access(paths) == dict.fromkeys(paths, ""), acls
