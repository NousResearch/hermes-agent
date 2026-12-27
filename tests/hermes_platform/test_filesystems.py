"""``hermes_platform.host.filesystems``: which filesystem holds a path, read from the host's own mount table."""

from __future__ import annotations

import os

import pytest

from hermes_platform.host.filesystems import filesystem_type, fs_type_from_mountinfo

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
