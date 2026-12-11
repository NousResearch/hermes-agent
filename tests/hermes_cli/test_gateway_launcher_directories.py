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
