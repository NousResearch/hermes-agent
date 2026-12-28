"""Windows machine policy for managed scope (#171661): an HKLM ``Policies`` value names the managed
folder, trusted only when nothing but SYSTEM/Administrators/TrustedInstaller can change it, and it
outranks the per-user-settable ``HERMES_MANAGED_DIR``. Readers are injected, so these run anywhere."""
from pathlib import Path

import pytest

from hermes_cli import managed_scope as ms

ADMINS, SYSTEM, USERS, AUTH_USERS, ALICE = "S-1-5-32-544", "S-1-5-18", "S-1-5-32-545", "S-1-5-11", "S-1-5-21-1-2-3-1001"
FULL, READ_EXEC, ADD_SUBDIR = 0x1F01FF, 0x1200A9, 0x4


def _admin_only(*extra):
    return ms.Security(ADMINS, (ms.Ace(0, 0, FULL, SYSTEM), ms.Ace(0, 0, FULL, ADMINS),
                                ms.Ace(0, 0, READ_EXEC, USERS), *extra))


def _tree(tmp_path):
    managed = tmp_path / "corp" / "hermes"
    managed.mkdir(parents=True)
    (managed / "config.yaml").write_text("display:\n  skin: org\n", encoding="utf-8")
    (managed / ".env").write_text("ORG=1\n", encoding="utf-8")
    return managed


def _resolve(value, overrides=None, reg_type=1, key=None):
    overrides = overrides or {}
    return ms._resolve_policy(lambda: (value, reg_type, key or _admin_only()),
                              lambda p: overrides.get(Path(p), _admin_only()), windows=False)


@pytest.mark.parametrize("case, expect_problem", [
    ("admin-only tree", None),
    # A stock drive root lets Authenticated Users create NEW folders; replacing ours needs more.
    ("users may add folders to an ancestor", None),
    ("inherit-only user write on the folder", None),
    ("user-writable config file", "lets S-1-5-21"),
    ("user-owned parent", "owned by S-1-5-21"),
    ("user may delete children of an ancestor", "lets S-1-5-11"),
    ("managed folder is a junction", "reparse point"),
    ("NULL DACL on .env", "no access list"),
    ("users may add files to the folder", "lets S-1-5-32-545"),
    ("REG_EXPAND_SZ value", "REG_SZ"),
    ("user may set the registry value", "registry key"),
    ("relative path", "not an absolute path"),
])
def test_policy_folder_is_trusted_only_when_admins_alone_control_it(tmp_path, case, expect_problem):
    managed = _tree(tmp_path)
    tweaks = {
        "users may add folders to an ancestor": ({managed.parent.parent: _admin_only(ms.Ace(0, 0, ADD_SUBDIR, AUTH_USERS))}, {}),
        "inherit-only user write on the folder": ({managed: _admin_only(ms.Ace(0, 0x0B, FULL, AUTH_USERS))}, {}),
        "user-writable config file": ({managed / "config.yaml": _admin_only(ms.Ace(0, 0x10, FULL, ALICE))}, {}),
        "user-owned parent": ({managed.parent: ms.Security(ALICE, ())}, {}),
        "user may delete children of an ancestor": ({managed.parent: _admin_only(ms.Ace(0, 0, 0x40, AUTH_USERS))}, {}),
        "managed folder is a junction": ({managed: ms.Security(None, (), reparse=True)}, {}),
        "NULL DACL on .env": ({managed / ".env": ms.Security(ADMINS, None)}, {}),
        "users may add files to the folder": ({managed: _admin_only(ms.Ace(0, 0, 0x2, USERS))}, {}),
        "REG_EXPAND_SZ value": ({}, {"reg_type": 2}),
        "user may set the registry value": ({}, {"key": _admin_only(ms.Ace(0, 0, 0x2, ALICE))}),
        "relative path": ({}, {"value": "corp/hermes"}),
    }
    overrides, kw = tweaks.get(case, ({}, {}))
    policy = _resolve(kw.pop("value", str(managed)), overrides, **kw)
    if expect_problem is None:
        assert policy == ms.ManagedPolicy(ms.POLICY_SOURCE, str(managed), managed, None)
    else:
        assert policy.path is None and expect_problem in policy.problem


def test_policy_checks_the_route_before_treating_a_missing_folder_as_absent(tmp_path, monkeypatch):
    parent = tmp_path / "redirect"
    parent.mkdir()
    path = parent / "missing"
    refused = _resolve(str(path), {parent: ms.Security(None, (), reparse=True)})
    assert refused.problem and "reparse point" in refused.problem
    assert _resolve(str(path)).problem is None
    monkeypatch.setattr(ms, "_fixed_drive", lambda _: False)
    policy = ms._resolve_policy(lambda: (r"Z:\shared", 1, _admin_only()),
                                lambda _: pytest.fail("must not read a mapped drive"), windows=True)
    assert policy.problem and "fixed" in policy.problem


def test_attribute_writes_are_not_read_only_and_env_io_does_not_stop_startup(tmp_path, monkeypatch):
    from hermes_cli import env_loader

    managed = _tree(tmp_path)
    for mask in (0x10, 0x100):
        assert _resolve(str(managed), {managed: _admin_only(ms.Ace(0, 0, mask, USERS))}).problem
    monkeypatch.setattr(ms, "get_managed_dir", lambda: managed)

    def denied(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(env_loader, "_load_dotenv_with_fallback", denied)
    env_loader._apply_managed_env()
    (managed / ".env").unlink()
    (managed / ".env").mkdir()
    env_loader._apply_managed_env()


def test_windows_policy_value_must_name_a_local_drive_path():
    for value in (r"\\fileserver\hermes", r"\\?\C:\hermes", r"C:hermes", r"\hermes", r"C:\corp\..\hermes"):
        assert ms._policy_path_problem(value, windows=True), value
    assert ms._policy_path_problem(r"C:\Program Files\Hermes\managed", windows=True) is None


def test_machine_policy_outranks_the_user_settable_env_var(tmp_path, monkeypatch):
    """With the policy set, ``HERMES_MANAGED_DIR`` is never consulted: a trusted folder is used, a
    refused one means no scope (strict loads fail closed), a missing one means no scope."""
    managed, mine = _tree(tmp_path), tmp_path / "mine"
    mine.mkdir()
    (mine / "config.yaml").write_text("display:\n  skin: mine\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(mine))

    def use(policy):
        monkeypatch.setattr(ms, "machine_policy", lambda: policy)
        ms.invalidate_managed_cache()

    use(None)  # control: no policy, the env var resolves as before
    assert ms.get_managed_dir() == mine

    use(ms.ManagedPolicy(ms.POLICY_SOURCE, str(managed), managed, None))
    assert ms.get_managed_dir() == managed
    assert ms.load_managed_config(strict=True) == {"display": {"skin": "org"}}

    use(ms.ManagedPolicy(ms.POLICY_SOURCE, str(managed), None, "file x lets S-1-1-0 change it"))
    assert ms.get_managed_dir() is None
    assert ms.load_managed_config() == {}
    with pytest.raises(PermissionError, match="machine policy refused"):
        ms.load_managed_config(strict=True)

    use(_resolve(str(tmp_path / "absent")))
    assert ms.get_managed_dir() is None
    assert ms.load_managed_config(strict=True) == {}


def test_machine_policy_survives_user_environment_and_unreadable_key(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "not a trusted signal")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path))
    monkeypatch.setattr(ms, "os_family", lambda: "win32")
    monkeypatch.setattr(ms, "_POLICY_CACHE", {})
    monkeypatch.setattr(ms, "READ_MACHINE_POLICY", True)

    def denied():
        raise PermissionError("policy unavailable")

    monkeypatch.setattr(ms, "read_windows_policy", denied)
    assert ms.get_managed_dir() is None
    with pytest.raises(PermissionError, match="machine policy refused"):
        ms.load_managed_config(strict=True)


@pytest.mark.platforms("windows")
def test_real_windows_acls_read_without_changing_anything(tmp_path):
    """Live readers on a real Windows host, read-only: a stock admin-only system folder passes, a
    folder the test user created does not, and an unset policy reads as None."""
    windows = Path(__import__("os").environ.get("SystemRoot", r"C:\Windows"))
    assert ms.validate_policy_dir(windows / "System32" / "drivers" / "etc", ms.read_windows_security) is None
    # Refused at the first user-controlled level: the profile folder above tmp_path on a CI runner
    # (an ACE lets the user change it), or the folder itself when the user owns it.
    problem = ms.validate_policy_dir(tmp_path, ms.read_windows_security) or ""
    assert "owned by S-1-5-21-" in problem or ("lets S-1-5-21-" in problem and "change it" in problem), problem
    found = ms.read_windows_policy()
    assert found is None or found[1] in (1, 2)
