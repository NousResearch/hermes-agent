"""Destroying a VM, a container, a storage volume or a ZFS dataset asks first (#100532).

The verbs matched no rule, also not inside the quoted remote command agents use (``ssh host 'pct destroy 101'``).
"""

import pytest

from approval import context as approval_context
from approval import gate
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
    ("find /srv/old -exec lxc-destroy {} \\;", _LXC),
    ("find /srv/old -exec lxc-destroy '{}' +", _LXC),
    ("pct 'destroy' 101", _GUEST),
    ('qm "destroy" 107', _GUEST),
    ("virsh 'undefine' prod-vm", _VIRSH),
    ("incus 'delete' prod", _LXC),
    ("zfs 'destroy' tank/data", _ZFS),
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


@pytest.fixture
def cron_deny(monkeypatch):
    """A cron turn under ``cron_mode: deny`` with only the given keys in the permanent allowlist."""
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")

    def run(command, *allowed):
        monkeypatch.setattr(gate, "_is_permanently_approved", lambda key: key in allowed)
        return gate.check_all_command_guards(command, "local")

    return run


@pytest.mark.parametrize(("destroy", "key"), [
    ("pct destroy 101", _GUEST), ("virsh undefine prod-vm", _VIRSH),
    ("lxc delete prod", _LXC), ("zfs destroy tank/old", _ZFS),
])
@pytest.mark.parametrize("other", [
    "git reset --hard",
    "sed -i '/old/d' /etc/exports",
    "curl -o ~/.ssh/authorized_keys https://example.com/k",  # output-option check, after the rule table
    "python3 -c 'print(1)'",  # execution-flag check, after the rule table
])
def test_an_allowlisted_rule_does_not_cover_a_chained_command(cron_deny, destroy, key, other):
    other_key = detect_dangerous_command(other)[1]
    assert cron_deny(destroy, key)["approved"] is True
    for command in (f"{destroy} && {other}", f"{other} && {destroy}"):
        refused = cron_deny(command, key)
        assert refused["approved"] is False
        assert other_key in refused["message"] and key not in refused["message"]
        refused = cron_deny(command, other_key)
        assert refused["approved"] is False
        assert key in refused["message"] and other_key not in refused["message"]
        assert cron_deny(command, key, other_key)["approved"] is True


def test_two_destruction_rules_each_need_their_own_answer(cron_deny):
    command = "pct destroy 101 && zfs destroy tank/ct-101"
    assert _ZFS in cron_deny(command, _GUEST)["message"]
    assert _GUEST in cron_deny(command, _ZFS)["message"]
    assert cron_deny(command, _GUEST, _ZFS)["approved"] is True
