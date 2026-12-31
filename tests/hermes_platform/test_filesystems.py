"""``hermes_platform.host.filesystems``: which filesystem holds a path, read from the host's own mount table."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

from hermes_platform.host import filesystems
from hermes_platform.host.filesystems import MountTableWatch, filesystem_type, fs_type_from_mountinfo

_MOUNTINFO = """\
22 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw,errors=remount-ro
24 22 0:21 / /proc rw,nosuid,nodev,noexec,relatime shared:12 - proc proc rw
61 22 8:17 / /media/usb rw,relatime shared:30 master:7 - vfat /dev/sdb1 rw,fmask=0022
62 22 0:52 / /mnt/share rw,relatime - nfs4 server:/export rw,vers=4.2
63 22 0:53 / /mnt/My\\040Drive rw - fuse.sshfs host:/ rw,user_id=1000
64 22 259:2 /home /srv/home rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw
"""


@pytest.mark.parametrize("major, minor, expected", [
    (259, 2, "ext4"), (8, 17, "vfat"), (0, 52, "nfs4"), (0, 53, "fuse.sshfs"), (0, 21, "proc"),
    (8, 1, None),
])
def test_mountinfo_device_lookup(major, minor, expected):
    assert fs_type_from_mountinfo(_MOUNTINFO, major, minor) == expected


def test_mountinfo_without_separator_or_type_is_unknown():
    assert fs_type_from_mountinfo("22 1 8:1 / / rw\n23 1 8:2 / /x rw - \n", 8, 1) is None
    assert fs_type_from_mountinfo("23 1 8:2 / /x rw - \n", 8, 2) is None


@pytest.mark.platforms("linux")
def test_linux_reads_the_real_mount_table(tmp_path):
    assert filesystem_type("/proc", os.stat("/proc").st_dev) == "proc"
    assert isinstance(filesystem_type(str(tmp_path), os.stat(tmp_path).st_dev), str)


@pytest.mark.platforms("macos")
def test_macos_reads_statfs(tmp_path):
    assert filesystem_type("/", os.stat("/").st_dev) in {"apfs", "hfs"}
    assert isinstance(filesystem_type(str(tmp_path), os.stat(tmp_path).st_dev), str)


@pytest.mark.platforms("linux")
def test_unreadable_mount_table_raises_instead_of_answering_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(filesystems, "_MOUNTINFO", str(tmp_path / "missing"))
    with pytest.raises(OSError):
        filesystem_type(str(tmp_path), os.stat(tmp_path).st_dev)


@pytest.mark.platforms("linux")
def test_mount_watch_is_stable_without_mounts_and_absent_without_proc(tmp_path, monkeypatch):
    watch = MountTableWatch()
    first = watch.generation()
    assert first is not None and watch.generation() == first == watch.generation()
    monkeypatch.setattr(filesystems, "_MOUNTINFO", str(tmp_path / "missing"))
    assert MountTableWatch().generation() is None


@pytest.mark.platforms("macos")
def test_mount_watch_has_no_signal_on_macos():
    assert MountTableWatch().generation() is None


_REMOUNT_PROBE = textwrap.dedent("""
    import json, os, subprocess, sys
    from hermes_platform.host.filesystems import MountTableWatch, filesystem_type
    point = sys.argv[1]
    watch = MountTableWatch()
    seen = [watch.generation()]
    subprocess.run(["mount", "-t", "tmpfs", "t", point], check=True)
    dev = os.stat(point).st_dev
    seen += [watch.generation(), watch.generation(), filesystem_type(point, dev)]
    subprocess.run(["umount", point], check=True)
    subprocess.run(["mount", "-t", "ramfs", "r", point], check=True)
    same_dev = os.stat(point).st_dev == dev
    seen += [watch.generation(), filesystem_type(point, os.stat(point).st_dev), same_dev]
    print(json.dumps(seen))
""")


@pytest.mark.platforms("linux")
def test_real_remount_moves_the_generation(tmp_path):
    """A mount namespace of our own (no privilege on the host): tmpfs, then ramfs on the same point."""
    unshare = shutil.which("unshare")
    if unshare is None:
        pytest.skip("unshare(1) unavailable")
    point = tmp_path / "m"
    point.mkdir()
    proc = subprocess.run([unshare, "-Urm", sys.executable, "-c", _REMOUNT_PROBE, str(point)],
                          capture_output=True, text=True, timeout=60, check=False,
                          cwd=os.path.dirname(os.path.dirname(os.path.dirname(filesystems.__file__))))
    if proc.returncode != 0 and ("Operation not permitted" in proc.stderr or "unshare failed" in proc.stderr):
        pytest.skip(f"user namespaces unavailable: {proc.stderr.strip()[-200:]}")
    assert proc.returncode == 0, proc.stderr
    g0, g1, g2, fs1, g3, fs2, _same_dev = json.loads(proc.stdout.strip().splitlines()[-1])
    assert g0 < g1 == g2 < g3
    assert (fs1, fs2) == ("tmpfs", "ramfs")


_FORK_PROBE = textwrap.dedent("""
    import json, os, select, signal, threading, types, warnings
    warnings.simplefilter("ignore", DeprecationWarning)  # fork() with a second thread is the point
    from hermes_platform.host import filesystems
    entered, release = threading.Event(), threading.Event()

    class Parked:  # the worker's first real generation() holds its lock while it polls
        def __init__(self):
            self.inner = select.poll()

        def register(self, fd, mask):
            self.inner.register(fd, mask)

        def poll(self, timeout):
            if threading.current_thread() is not threading.main_thread():
                entered.set()
                release.wait(30)
            return self.inner.poll(timeout)

    filesystems.select = types.SimpleNamespace(poll=Parked, POLLPRI=select.POLLPRI, POLLERR=select.POLLERR)
    watch = filesystems.MountTableWatch()
    worker = threading.Thread(target=watch.generation)
    worker.start()
    assert entered.wait(10)
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        signal.alarm(10)  # a wedged child dies here instead of hanging the test
        os.write(w, json.dumps(watch.generation()).encode())
        os._exit(0)
    os.close(w)
    release.set()
    worker.join(10)
    _, status = os.waitpid(pid, 0)
    print(json.dumps([os.waitstatus_to_exitcode(status), json.loads(os.read(r, 64) or b"null")]))
""")


@pytest.mark.platforms("linux")
def test_fork_while_another_thread_holds_the_watch_lock_does_not_wedge_the_child():
    proc = subprocess.run([sys.executable, "-c", _FORK_PROBE], capture_output=True, text=True,
                          timeout=60, check=False,
                          cwd=os.path.dirname(os.path.dirname(os.path.dirname(filesystems.__file__))))
    assert proc.returncode == 0, proc.stderr
    exit_code, child_generation = json.loads(proc.stdout.strip().splitlines()[-1])
    assert exit_code == 0  # -SIGALRM: the child waited on a lock no thread of its own holds
    assert isinstance(child_generation, int)


def test_a_mount_point_is_found_by_its_exact_name(monkeypatch, tmp_path):
    """The kernel writes a space or a backslash in the name as an octal escape."""
    table = tmp_path / "mountinfo"
    table.write_bytes(rb"36 35 8:1 /home/f /work/my\040file\134x.txt rw,relatime - ext4 /dev/sda1 rw" + b"\n")
    monkeypatch.setattr(filesystems, "_MOUNTINFO", str(table))
    assert filesystems.is_mount_point("/work/my file\\x.txt")
    assert not filesystems.is_mount_point("/work/my") and not filesystems.is_mount_point("/work")
    monkeypatch.setattr(filesystems, "_MOUNTINFO", str(tmp_path / "missing"))
    assert not filesystems.is_mount_point("/work/my file\\x.txt")
