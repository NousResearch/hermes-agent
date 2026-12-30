"""Destroying a VM, a container, a storage volume or a ZFS dataset asks first (#100532).

The verbs matched no rule, also not inside the quoted remote command agents use (``ssh host 'pct destroy 101'``).
"""

import pytest

from approval.detection.patterns import detect_dangerous_command

_GUEST = "pct/qm destroy (Proxmox container/VM destruction)"
_VIRSH = "virsh undefine/vol-delete (VM definition or storage volume destruction)"
_LXC = "lxc/incus delete (container/VM destruction)"
_ZFS = "zfs/zpool destroy (dataset/pool destruction)"


@pytest.mark.parametrize(("command", "description"), [
    ("pct destroy 101", _GUEST),
    ("sudo qm destroy 107 --purge --destroy-unreferenced-disks", _GUEST),
    ("ssh root@pve2 'pct destroy 101'", _GUEST),
    ("virsh undefine prod-vm --remove-all-storage", _VIRSH),
    ("virsh --connect qemu:///system undefine prod-vm", _VIRSH),
    ("virsh vol-delete --pool default disk.qcow2", _VIRSH),
    ("lxc delete prod", _LXC),
    ("incus rm prod", _LXC),
    ("incus --project web remove prod", _LXC),
    ("lxc-destroy -n prod", _LXC),
    ("lxc-destroy prod", _LXC),
    ('lxc-destroy "$c"', _LXC),
    ("lxc-ls | xargs -n1 lxc-destroy", _LXC),
    ("zfs destroy -r tank/data", _ZFS),
    ("ssh nas \"zpool destroy tank\"", _ZFS),
])
def test_destruction_asks(command, description):
    assert detect_dangerous_command(command) == (True, description, description)


@pytest.mark.parametrize("command", [
    "pct list", "pct status 101", "pct stop 101", "qm config 107",
    "virsh list --all", "virsh destroy prod-vm", "virsh dumpxml prod-vm",
    "man lxc-destroy", "cat docs/lxc-destroy.md", "lxc-destroy-helper --version", "lxc list", "incus config show prod", "lxc-ls -f",
    "zfs list -t snapshot", "zfs snapshot tank/data@now", "zpool status",
])
def test_reads_and_power_off_stay_quiet(command):
    assert detect_dangerous_command(command) == (False, None, None)
