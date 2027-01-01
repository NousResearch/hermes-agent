"""The lifecycle guard refuses lifecycle verbs on this process's own systemd unit (#162851).

The gateway may run under any unit name, so Branch C's ``hermes[.-]?gateway`` anchor cannot see
``systemctl stop <own unit>``. These tests fake the cgroup read; they execute nothing.
"""

from __future__ import annotations

import pytest

from cron import lifecycle_guard
from cron.lifecycle_guard import _self_systemd_unit

OWN_UNIT = "hermes-pristine-gateway"
OWN_UNIT_VERBS = [
    "restart",
    "stop",
    "start",
    "try-restart",
    "condrestart",
    "reload-or-restart",
    "reload-or-try-restart",
    "try-reload-or-restart",
    "force-reload",
    "kill",
]
LABEL_NAMED_VERBS = [
    "try-restart",
    "condrestart",
    "reload-or-restart",
    "reload-or-try-restart",
    "try-reload-or-restart",
    "force-reload",
    "kill",
]


def _fake_cgroup(monkeypatch, text):
    monkeypatch.setattr(lifecycle_guard, "_read_proc_self_cgroup", lambda: text)


@pytest.fixture
def supervised(monkeypatch):
    """This process runs as hermes-pristine-gateway.service (an arbitrary unit name)."""
    _fake_cgroup(monkeypatch, "0::/system.slice/hermes-pristine-gateway.service\n")
    return OWN_UNIT


def _blocked(command: str) -> bool:
    return lifecycle_guard.contains_gateway_lifecycle_command(command)


# --- identity --------------------------------------------------------------------------------


def test_own_unit_is_read_from_cgroup_v2(monkeypatch):
    _fake_cgroup(monkeypatch, "0::/system.slice/hermes-pristine-gateway.service\n")
    assert _self_systemd_unit() == "hermes-pristine-gateway"


def test_own_unit_is_read_from_cgroup_v1_name_systemd(monkeypatch):
    _fake_cgroup(
        monkeypatch,
        "12:pids:/system.slice/hermes-pristine-gateway.service\n"
        "1:name=systemd:/system.slice/hermes-pristine-gateway.service\n",
    )
    assert _self_systemd_unit() == "hermes-pristine-gateway"


def test_deepest_service_component_is_this_processes_unit(monkeypatch):
    _fake_cgroup(
        monkeypatch,
        "0::/user.slice/user-1000.slice/user@1000.service/app.slice/hermes-sample-a-gateway.service\n",
    )
    assert _self_systemd_unit() == "hermes-sample-a-gateway"


def test_unreadable_cgroup_adds_no_target(monkeypatch):
    _fake_cgroup(monkeypatch, None)
    assert _self_systemd_unit() is None
    assert _blocked("systemctl restart hermes-pristine-gateway.service") is False


def test_cgroup_without_a_service_component_adds_no_target(monkeypatch):
    _fake_cgroup(monkeypatch, "0::/docker/0123456789abcdef\n")
    assert _self_systemd_unit() is None


def test_cgroup_read_failure_never_raises(monkeypatch):
    def explode():
        raise OSError("unreadable")

    monkeypatch.setattr(lifecycle_guard, "_read_proc_self_cgroup", explode)
    assert _self_systemd_unit() is None
    assert _blocked("systemctl restart hermes-pristine-gateway") is False


# --- lifecycle verbs on the own unit ---------------------------------------------------------


@pytest.mark.parametrize("verb", OWN_UNIT_VERBS)
@pytest.mark.parametrize("suffix", ["", ".service"])
def test_own_unit_refused_for_each_lifecycle_verb(supervised, verb, suffix):
    command = f"systemctl {verb} {supervised}{suffix}"
    assert _blocked(command) is True
    assert lifecycle_guard.scan_gateway_lifecycle(command)[0] is True


@pytest.mark.parametrize(
    "command",
    [
        "sudo systemctl restart {unit}.service",
        "sudo systemctl condrestart {unit}.service",
        "systemctl --user restart {unit}",
        "systemctl -H example.invalid restart {unit}.service",
        "systemctl --type service restart {unit}",
        "systemctl --signal=TERM kill {unit}",
        "/usr/bin/systemctl stop {unit}.service",
        'systemctl rest"art" {unit}.service',
        "systemctl restart --no-block {unit}",
    ],
)
def test_own_unit_refused_through_wrappers_and_options(supervised, command):
    assert _blocked(command.format(unit=supervised)) is True


# --- argv-list form (subprocess.run([...]), #68289) ------------------------------------------


@pytest.mark.parametrize(
    "template",
    [
        'subprocess.run(["systemctl", "restart", "{unit}.service"])',
        'subprocess.run(["/usr/bin/systemctl", "stop", "{unit}"])',
        'subprocess.run(["sudo", "systemctl", "condrestart", "{unit}.service"])',
        'subprocess.run(["systemctl", "--user", "try-reload-or-restart", "{unit}.service"])',
    ],
)
def test_own_unit_refused_in_argv_list_form(supervised, template):
    assert _blocked(template.format(unit=supervised)) is True


def test_argv_list_form_of_a_label_named_gateway_stays_blocked(supervised):
    assert _blocked('subprocess.run(["systemctl", "restart", "hermes-gateway"])') is True


def test_argv_list_form_of_another_unit_stays_allowed(supervised):
    assert _blocked('subprocess.run(["systemctl", "restart", "nginx.service"])') is False


# --- verbs and targets that stay allowed -----------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "systemctl restart nginx.service",
        "systemctl stop postgresql",
        "systemctl restart hermes-sample-b-gateway.service",
        "systemctl condrestart nginx.service",
        "systemctl force-reload nginx.service",
        "systemctl reload-or-try-restart nginx.service",
        "systemctl reload {unit}.service",
        "systemctl status {unit}.service",
        "systemctl is-active {unit}.service",
        "echo systemctl restart {unit}.service",
        'grep -n "systemctl restart {unit}" /var/log/daemon.log',
    ],
)
def test_other_units_and_non_lifecycle_verbs_allowed(supervised, command):
    assert _blocked(command.format(unit=supervised)) is False


# --- existing label-named behaviour ----------------------------------------------------------


def test_label_named_gateway_stays_blocked_under_a_custom_own_unit(supervised):
    assert _blocked("systemctl restart hermes-gateway.service") is True


@pytest.mark.parametrize("verb", LABEL_NAMED_VERBS)
def test_new_verbs_blocked_for_a_label_named_gateway(supervised, verb):
    assert _blocked(f"systemctl {verb} hermes-gateway") is True


def test_unreadable_cgroup_leaves_existing_verdicts_unchanged(monkeypatch):
    _fake_cgroup(monkeypatch, None)
    assert _blocked("systemctl restart hermes-gateway") is True
    assert _blocked("systemctl restart nginx.service") is False


# --- reviewer forms that hid the own-unit systemctl (PR 177063) -------------------------------

# Each pair is (own unit refused, another unit allowed). `{unit}` is filled by the fixture.
_REVIEWER_OWN_AND_OTHER = [
    (
        "if true; then systemctl restart {unit}; fi",
        "if true; then systemctl restart nginx; fi",
    ),
    (
        "for x in 1; do systemctl restart {unit}; done",
        "for x in 1; do systemctl restart nginx; done",
    ),
    (
        "r() {{ systemctl restart {unit}; }}; r",
        "r() {{ systemctl restart nginx; }}; r",
    ),
    (
        'os.system("systemctl restart {unit}")',
        'os.system("systemctl restart nginx")',
    ),
    (
        "service {unit} restart",
        "service nginx restart",
    ),
    (
        "sudo service {unit} restart",
        "sudo service nginx restart",
    ),
    (
        "systemctl disable --now {unit}",
        "systemctl disable --now nginx",
    ),
    (
        "systemctl mask --now {unit}",
        "systemctl mask --now nginx",
    ),
]


@pytest.mark.parametrize("own_form, other_form", _REVIEWER_OWN_AND_OTHER)
def test_reviewer_form_refuses_own_unit_and_allows_another(supervised, own_form, other_form):
    assert _blocked(own_form.format(unit=supervised)) is True
    assert _blocked(other_form) is False


def test_os_system_quoted_own_unit_name_is_refused(supervised):
    """A one-token os.system payload may still carry quotes around the unit operand."""
    assert _blocked(f'os.system("systemctl restart \'{supervised}\'")') is True
    assert _blocked(f"os.system('systemctl restart \"{supervised}\"')") is True


def test_service_status_on_own_unit_stays_allowed(supervised):
    assert _blocked(f"service {supervised} status") is False
    assert _blocked(f"sudo service {supervised} status") is False
    assert _blocked(f"service {supervised}.service status") is False


def test_disable_or_mask_without_now_stays_allowed(supervised):
    """disable/mask without --now does not stop the running unit."""
    assert _blocked(f"systemctl disable {supervised}") is False
    assert _blocked(f"systemctl mask {supervised}") is False


@pytest.mark.parametrize(
    "command",
    [
        "systemctl status {unit}.service",
        "systemctl is-active {unit}.service",
        "echo systemctl restart {unit}.service",
        'grep -n "systemctl restart {unit}" /var/log/daemon.log',
        'git commit -m "systemctl restart {unit}"',
        "echo service {unit} restart",
        'git commit -m "service {unit} restart"',
    ],
)
def test_status_and_mentions_of_reviewer_forms_stay_allowed(supervised, command):
    assert _blocked(command.format(unit=supervised)) is False
