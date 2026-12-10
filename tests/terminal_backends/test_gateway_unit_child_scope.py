"""The gateway-unit-child gate: scopes for terminal commands spawned by kanban workers.

#70716 wrapped the terminal children of the gateway *process* only: the PID-file
ownership check in ``_is_supervised_gateway_process`` is False inside a kanban
``agent.managed_worker`` (a direct child of the gateway that still runs in the
unit's cgroup), so its terminal children loaded the gateway cgroup unscoped —
the same failure domain the fix closed. ``_is_gateway_unit_child_process`` proves
descendance with a PPid walk to the live gateway PID plus cgroup equality, so a
process the gateway merely env-poisoned (any CLI launched from a gateway-owned
shell) or a descendant already in its own scope (the ``kanban_worker_client``
watchdog) stays out.
"""

from __future__ import annotations

import os

import pytest

from gateway import systemd_scope

pytestmark = pytest.mark.platforms("linux")

_GATEWAY_PID = 999_999  # a PID the real test process can never own
_MID = 111_111  # parent between self and the gateway (the managed worker)


@pytest.fixture(autouse=True)
def _worker_identity(monkeypatch):
    """Env + gateway record a managed worker's spawn env actually carries."""
    monkeypatch.setenv("_HERMES_GATEWAY", "1")
    monkeypatch.setattr("gateway.restart.is_supervised_gateway_launch", lambda environ=None: True)
    monkeypatch.setattr("gateway.status.get_running_pid",
                        lambda *, cleanup_stale=False: _GATEWAY_PID)


def _fake_proc(monkeypatch, ppid_map, cgroup_map):
    monkeypatch.setattr(systemd_scope, "_proc_status_ppid", ppid_map.get)
    monkeypatch.setattr(systemd_scope, "_proc_cgroup_lines", cgroup_map.get)


_UNIT_CGROUP = ["0::/user.slice/user-0.slice/user@0.service/app.slice/hermes-gateway.service"]
_SCOPE_CGROUP = ["0::/user.slice/user-0.slice/user@0.service/app.slice/hermes-worker-kanban-x.scope"]


def test_unit_child_in_gateway_cgroup_is_true(monkeypatch):
    # self -> _MID -> gateway, all in the gateway unit cgroup (a managed worker).
    _fake_proc(monkeypatch,
               {os.getpid(): _MID, _MID: _GATEWAY_PID},
               {os.getpid(): _UNIT_CGROUP, _GATEWAY_PID: _UNIT_CGROUP})
    assert systemd_scope._is_gateway_unit_child_process() is True


def test_indirect_descendant_counts(monkeypatch):
    # A deeper chain (execute_code kernel under the worker) is still a unit child.
    deeper = 222_222
    _fake_proc(monkeypatch,
               {os.getpid(): deeper, deeper: _MID, _MID: _GATEWAY_PID},
               {os.getpid(): _UNIT_CGROUP, _GATEWAY_PID: _UNIT_CGROUP})
    assert systemd_scope._is_gateway_unit_child_process() is True


def test_scoped_descendant_is_excluded(monkeypatch):
    # The kanban_worker_client watchdog: parented by the gateway, but in its own
    # scope — scoping its children would nest scopes for nothing.
    _fake_proc(monkeypatch,
               {os.getpid(): _GATEWAY_PID},
               {os.getpid(): _SCOPE_CGROUP, _GATEWAY_PID: _UNIT_CGROUP})
    assert systemd_scope._is_gateway_unit_child_process() is False


def test_env_poisoned_cli_is_excluded(monkeypatch):
    # A CLI the user launched from a gateway-owned shell inherits every marker
    # but is parented by their shell, not the gateway: the walk never arrives.
    shell = 555_555
    _fake_proc(monkeypatch,
               {os.getpid(): shell, shell: 1},
               {os.getpid(): _UNIT_CGROUP, _GATEWAY_PID: _UNIT_CGROUP})
    assert systemd_scope._is_gateway_unit_child_process() is False


def test_gateway_pid_itself_is_not_a_unit_child(monkeypatch):
    # The gateway process owns the PID file: that is the OTHER function's case.
    monkeypatch.setattr("gateway.status.get_running_pid",
                        lambda *, cleanup_stale=False: os.getpid())
    _fake_proc(monkeypatch, {}, {os.getpid(): _UNIT_CGROUP})
    assert systemd_scope._is_gateway_unit_child_process() is False


def test_missing_env_marker_is_false(monkeypatch):
    monkeypatch.delenv("_HERMES_GATEWAY", raising=False)
    _fake_proc(monkeypatch,
               {os.getpid(): _GATEWAY_PID},
               {os.getpid(): _UNIT_CGROUP, _GATEWAY_PID: _UNIT_CGROUP})
    assert systemd_scope._is_gateway_unit_child_process() is False


def test_no_live_gateway_record_is_false(monkeypatch):
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *, cleanup_stale=False: None)
    _fake_proc(monkeypatch,
               {os.getpid(): _GATEWAY_PID},
               {os.getpid(): _UNIT_CGROUP, _GATEWAY_PID: _UNIT_CGROUP})
    assert systemd_scope._is_gateway_unit_child_process() is False


def test_unsupervised_launch_is_false(monkeypatch):
    # A plain foreground `hermes gateway run` (no launcher marker, no INVOCATION_ID):
    # no user manager to scope into, the same parity the other gates keep.
    monkeypatch.setattr("gateway.restart.is_supervised_gateway_launch", lambda environ=None: False)
    _fake_proc(monkeypatch,
               {os.getpid(): _GATEWAY_PID},
               {os.getpid(): _UNIT_CGROUP, _GATEWAY_PID: _UNIT_CGROUP})
    assert systemd_scope._is_gateway_unit_child_process() is False


def test_walk_is_bounded(monkeypatch):
    # A chain that never reaches the gateway must terminate, not loop forever.
    chain = {os.getpid(): 1_000_003}
    for pid in range(1_000_003, 1_000_003 + 64):
        chain[pid] = pid + 1
    _fake_proc(monkeypatch, chain,
               {os.getpid(): _UNIT_CGROUP, _GATEWAY_PID: _UNIT_CGROUP})
    assert systemd_scope._is_gateway_unit_child_process(max_hops=8) is False


def test_vanished_ancestor_reads_as_false(monkeypatch):
    # /proc entries disappear mid-walk (process exit): the probe must fail closed.
    _fake_proc(monkeypatch, {os.getpid(): None}, {})
    assert systemd_scope._is_gateway_unit_child_process() is False
