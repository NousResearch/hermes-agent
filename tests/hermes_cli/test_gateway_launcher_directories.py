"""Launcher directories root makes for another account's service (``gateway_service_writes.open_launcher_dirs``):
created closed and opened on a verified descriptor; an existing one the account cannot enter is refused
with the chmod for the class that applies."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_service_writes

pytestmark = pytest.mark.platforms("linux")  # ownership and search bits are POSIX


@pytest.mark.parametrize(("who", "mode", "same_uid", "in_group"), [
    ("u", 0o070, True, True), ("g", 0o701, False, True), ("o", 0o700, False, False),
], ids=["owner", "group", "other"])
def test_the_refusal_names_the_chmod_that_lets_the_account_enter(tmp_path, monkeypatch, request, who, mode,
                                                                   same_uid, in_group):
    """The class is chosen as the kernel does (owner, else group, else other: an owner in the group gets
    no group bits); running the printed
    chmod lets the account in, and the retry publishes."""
    import pwd

    def stat_mode(path):
        return path.stat().st_mode & 0o7777

    real = tmp_path / "checkout"
    (real / ".hermes").mkdir(parents=True)
    (real / ".hermes").chmod(mode)
    request.addfinalizer(lambda: (real / ".hermes").chmod(0o755))  # the runner removes the tree afterwards
    uid = os.geteuid() if same_uid else os.geteuid() + 1
    gid = os.getgid() if in_group else 0o7654321
    real_getpwnam = pwd.getpwnam
    monkeypatch.setattr(pwd, "getpwnam", lambda name: SimpleNamespace(pw_name=name, pw_uid=uid, pw_gid=gid)
                        if name == "svc" else real_getpwnam(name))

    with pytest.raises(RuntimeError) as refused:
        gateway_service_writes.open_launcher_dirs(real, real / ".hermes" / "bin", (uid, "svc"))
    (command,) = [part for part in str(refused.value).split("`") if part.startswith("chmod ")]
    assert shlex.split(command)[1] == f"{who}+x"
    subprocess.run(shlex.split(command), check=True)

    gateway_service_writes.open_launcher_dirs(real, real / ".hermes", (uid, "svc"))  # the retry's check passes (nothing to make)
    assert stat_mode(real / ".hermes") == mode | {"u": 0o100, "g": 0o010, "o": 0o001}[who]


@pytest.mark.parametrize("change", ["replaced", "opened-up", "linked"])
def test_a_launcher_directory_changed_after_its_mkdir_is_not_opened_up(tmp_path, monkeypatch, change):
    """Between the mkdir and the descriptor: another directory in its place, a mode opened to others, or
    a link in its place stops publication; nothing is chmodded."""
    real = tmp_path / "checkout"
    real.mkdir()
    target = real / ".hermes"
    real_lstat = os.lstat

    def lstat(path, *a, **k):
        info = real_lstat(path, *a, **k)
        if Path(path) == target:
            if change == "replaced":  # a new inode: made while the first still exists
                os.mkdir(tmp_path / "other", 0o700)
                os.rmdir(target)
                os.rename(tmp_path / "other", target)
            elif change == "opened-up":
                os.chmod(target, 0o777)
            else:  # the directory itself, moved out of the checked route behind a link
                os.rename(target, tmp_path / "elsewhere")
                os.symlink(tmp_path / "elsewhere", target)
        return info

    view = {n: getattr(os, n) for n in dir(os) if not n.startswith("__")}
    monkeypatch.setattr(gateway_service_writes, "os", SimpleNamespace(**{**view, "lstat": lstat}))
    monkeypatch.setattr("pwd.getpwnam", lambda name: SimpleNamespace(pw_name=name, pw_uid=os.geteuid() + 1,
                                                                     pw_gid=0o7654321))

    with pytest.raises((RuntimeError, OSError)):
        gateway_service_writes.open_launcher_dirs(real, target / "bin", (os.geteuid() + 1, "svc"))

    assert not (target / "bin").exists()
    assert target.stat().st_mode & 0o777 != 0o755  # (for the link: the moved directory it names)


@pytest.mark.parametrize("which", ["relative-safe", "relative-through-writable", "loop", "dotdot-in-link-target",
                                   "dotdot-after-link-in-input"])
def test_launcher_route_is_walked_as_the_kernel_resolves_it(monkeypatch, tmp_path, which):
    """``..`` after a link is taken from the link's target, not cancelled against the link's name."""
    import pwd

    monkeypatch.setattr(pwd, "getpwnam", lambda _name: SimpleNamespace(pw_uid=os.geteuid() + 1, pw_gid=0o7654321))
    owner = (os.geteuid() + 1, "hermes-test-svc")
    route = tmp_path / "route"
    (route / "safe" / "safe").mkdir(parents=True)
    (route / "writable" / "nested").mkdir(parents=True)
    (route / "writable").chmod(0o777)
    link = route / "link"
    link.symlink_to({"relative-safe": "safe", "loop": "link", "dotdot-in-link-target": "writable/nested/../../safe"}
                    .get(which, "writable/nested"))
    root = link / ".." / "safe" if which == "dotdot-after-link-in-input" else link

    checked = gateway_service_writes.launcher_root(root, owner)

    assert (checked is None) is (which != "relative-safe")
    if checked is not None:
        assert checked == ((route / "safe").resolve(), (route / "safe").resolve() / ".hermes" / "bin")


def _uid_named_like_another(monkeypatch, tmp_path, uid: int, name="shared-name", name_uid=27182, gid=0o7654):
    """NSS that names *uid* ``shared-name``, a name whose own entry is another uid; a numeric name has none."""
    import pwd

    by_uid, by_name = pwd.getpwuid, pwd.getpwnam

    def entry(pw_name, pw_uid):
        return pwd.struct_passwd((pw_name, "x", pw_uid, gid, "", str(tmp_path), "/bin/false"))

    monkeypatch.setattr(pwd, "getpwuid", lambda u: entry(name, u) if u == uid else by_uid(u))
    monkeypatch.setattr(pwd, "getpwnam", lambda n: entry(n, name_uid) if n == name else by_name(n))


def test_a_numeric_account_reaches_its_launcher_by_uid(tmp_path, monkeypatch):
    """``User=31415``: the launcher route and the directories made for it are judged with uid 31415's
    entry (its group and that entry's supplementary groups), never by looking ``31415`` up as a name."""
    _uid_named_like_another(monkeypatch, tmp_path, 31415)
    asked = []
    monkeypatch.setattr(os, "getgrouplist", lambda name, gid: asked.append((name, gid)) or [gid])
    root = tmp_path / "checkout"
    root.mkdir()

    checked = gateway_service_writes.launcher_root(root, (31415, "31415"))
    assert checked is not None
    gateway_service_writes.open_launcher_dirs(checked[0], checked[1], (31415, "31415"))

    assert (root / ".hermes" / "bin").is_dir() and set(asked) == {("shared-name", 0o7654)}


def test_a_numeric_account_of_this_process_gets_its_launcher_with_the_uids_group(tmp_path, monkeypatch):
    """The same-account leg chowns the published tree to the uid's own entry's group."""
    from hermes_cli import _launchers, gateway as gw, gateway_launcher_viability

    uid = os.geteuid()
    _uid_named_like_another(monkeypatch, tmp_path, uid, gid=os.getegid())
    root = tmp_path / "checkout"
    (root / ".hermes" / "bin").mkdir(parents=True)
    monkeypatch.setattr(gateway_launcher_viability, "service_launcher_scope",
                        lambda **k: (root, tmp_path / "home", (uid, str(uid))))
    monkeypatch.setattr(_launchers, "publishes_service_launcher", lambda r: True)

    def publish(r, out):
        return [str(out / name) for name in _launchers.ENTRY_POINTS if not (out / name).touch()]
    monkeypatch.setattr(_launchers, "ensure_install_launchers", publish)
    chowned = []
    monkeypatch.setattr(os, "chown", lambda path, u, g: chowned.append((u, g)))

    gw._prepare_service_launcher(system=True, run_as_user=str(uid))

    assert chowned and set(chowned) == {(uid, os.getegid())}


@pytest.mark.parametrize("marker", ["shared-name", "31415"], ids=["marker-of-the-reverse-name", "marker-named-31415"])
@pytest.mark.parametrize("account", ["31415", "named", "4000000000"],
                         ids=["uid-whose-name-is-another-uid", "named-account", "uid-without-entry"])
def test_linger_targets_the_account_as_written(tmp_path, monkeypatch, capsys, account, marker):
    """``loginctl`` gets ``User=`` as written: uid 31415 (which NSS names after uid 27182) is queried and
    enabled as ``31415``, the bus wait is that uid, whatever linger marker exists (logind names markers by
    passwd name, so neither ``shared-name``'s nor one for an account literally named ``31415`` is its);
    a named account is passed by name as before; a uid with no entry is skipped with a note."""
    import pwd
    import subprocess as sp

    from hermes_cli import gateway as gw

    _uid_named_like_another(monkeypatch, tmp_path, 31415)  # getpwnam("shared-name") is uid 27182
    if account == "named":
        account = "linger-named"
        by_name = pwd.getpwnam
        monkeypatch.setattr(pwd, "getpwnam", lambda n: pwd.struct_passwd(
            (n, "x", 31416, 0, "", str(tmp_path), "/bin/false")) if n == account else by_name(n))
    calls, waited = [], []

    def run(argv, **k):
        calls.append(argv)
        return sp.CompletedProcess(argv, 0, "no\n" if "show-user" in argv else "", "")
    monkeypatch.setattr(gw.subprocess, "run", run)
    monkeypatch.setattr(gw.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(gw, "is_linux", lambda: True)
    monkeypatch.setattr(gw, "is_termux", lambda: False)
    monkeypatch.setattr(gw, "_wait_for_target_user_bus", lambda uid: waited.append(uid) or True)
    monkeypatch.setattr(gw, "_systemd_unit_is_active", lambda **k: False)
    exists = Path.exists  # another account lingers; that says nothing about uid 31415
    monkeypatch.setattr(Path, "exists", lambda self: str(self) == f"/var/lib/systemd/linger/{marker}" or exists(self))

    gw._ensure_system_service_linger(account)

    loginctl = [argv[1:3] for argv in calls if argv[0] == "loginctl"]
    if account == "4000000000":
        assert (loginctl, waited) == ([], []) and "has no account on this host" in capsys.readouterr().out
    else:
        assert loginctl == [["show-user", account], ["enable-linger", account]]
        assert waited == [{"31415": 31415, "linger-named": 31416}[account]]


def test_the_launcher_note_for_a_numeric_account_names_the_uid_to_sudo(tmp_path):
    """``sudo -u 31415`` would look the digits up as a name; the note names the uid as ``#31415``."""
    root = tmp_path / "checkout"
    root.mkdir()

    with pytest.raises(RuntimeError) as refused:
        gateway_service_writes.keep_account_launcher(root, "31415")

    assert "sudo -u '#31415' -- " in str(refused.value)
