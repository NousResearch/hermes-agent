"""Which /etc/fstab entries count as a declared filesystem that is not mounted."""

from hermes_platform.host.declared_mounts import absent_from, declared_mount_points

FSTAB = rb"""
# /etc/fstab: static file system information
UUID=1111 / ext4 defaults 0 1
UUID=2222 none swap sw 0 0
/dev/sdb1 /srv/hx-home/u/mounted ext4 defaults,nofail 0 2
/dev/sdb2 /srv/hx-home/u/missing/ ext4 defaults,nofail 0 2
/dev/sdb3 /srv/hx-home/u/unplugged ext4 noauto,nofail 0 2
/dev/sdb4 /srv/hx-home/u/my\040disk ext4 nofail 0 2
/dev/sdb5 /srv/hx-home/u/gone\040disk ext4 nofail 0 2
/dev/sdb6 /srv/hx-elsewhere/data ext4 nofail 0 2
/dev/sdb7 /srv/hx-home/u/on-demand ext4 nofail,x-systemd.automount 0 2
"""
# id parent major:minor root mountpoint opts ... - fstype source superopts
MOUNTINFO = rb"""
25 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw
40 25 8:17 / /srv/hx-home/u/mounted rw,relatime shared:2 - ext4 /dev/sdb1 rw
41 25 8:20 / /srv/hx-home/u/my\040disk rw,relatime shared:3 - ext4 /dev/sdb4 rw
42 25 0:34 / /srv/hx-home/u/on-demand rw,relatime shared:4 - autofs systemd-1 rw,fd=40,direct
"""


def test_a_declared_filesystem_is_missing_only_when_meant_to_be_mounted_in_scope_and_absent():
    in_home = declared_mount_points(FSTAB, "/srv/hx-home/u")
    assert absent_from(MOUNTINFO, in_home) == ("/srv/hx-home/u/missing", "/srv/hx-home/u/gone disk")
    assert absent_from(MOUNTINFO, declared_mount_points(FSTAB, "/srv/hx-elsewhere")) == ("/srv/hx-elsewhere/data",)
