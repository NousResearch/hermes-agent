"""Managed turn workers run in their own systemd scope, bound to the gateway unit.

A turn's ``agent.managed_worker`` child (and every command it starts) used to land in the
gateway's cgroup. These tests pin the scope argv, its lifetime binding to the gateway unit, the
unit-stem naming the ExecStopPost reaper relies on, and every degrade-to-plain-argv path.
"""

import logging
import os
import sys

import pytest

import tools.process_registry as pr
from gateway import cgroup_cleanup
from tools.process_registry import _systemd_scope_argv, managed_worker_scope_argv

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only: systemd scopes")

ARGV = [sys.executable, "-m", "agent.managed_worker"]


def _properties(argv):
    return [argv[index + 1] for index, value in enumerate(argv[:-1]) if value == "--property"]


def _cgroup(monkeypatch, template):
    uid = os.getuid()
    monkeypatch.setattr(cgroup_cleanup, "_own_cgroup_path", lambda: template.format(uid=uid))
    cgroup_cleanup.own_user_unit.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_unit_cache():
    cgroup_cleanup.own_user_unit.cache_clear()
    yield
    cgroup_cleanup.own_user_unit.cache_clear()


@pytest.fixture
def gateway_host(monkeypatch):
    """A supervised gateway in a user unit with working ``systemd-run --user --scope``."""
    monkeypatch.delenv("HERMES_MANAGED_WORKER_SCOPE", raising=False)
    monkeypatch.setattr(pr, "_IS_LINUX", True)
    monkeypatch.setattr(pr, "_is_supervised_gateway_process", lambda: True)
    monkeypatch.setattr(pr, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(pr, "_worker_memory_max_bytes", lambda: 4 * 1024 ** 3)
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    _cgroup(monkeypatch, "/user.slice/user-{uid}.slice/user@{uid}.service/hermes.slice/"
                         "hermes-gateways.slice/apollo-gateway.service")


class TestScopeArgvBinding:
    def test_unbound_scope_argv_is_unchanged(self):
        """The fg/background callers pass no binding: their argv must not grow new properties."""
        argv = _systemd_scope_argv("/usr/bin/systemd-run", "hermes-worker-x", "true")
        assert not any(p.split("=", 1)[0] in {"BindsTo", "Before", "After", "TimeoutStopSec"}
                       for p in _properties(argv))
        assert not any(a.startswith("--slice") for a in argv)

    def test_bound_scope_stops_after_the_unit_it_is_bound_to(self):
        argv = _systemd_scope_argv("/usr/bin/systemd-run", "x", "true", bind_to="g.service",
                                   memory_max=123 * 1024 ** 2, slice="hermes-gateways.slice")
        props = _properties(argv)
        assert "BindsTo=g.service" in props
        # Before= (not After=): stop order is reversed, so the gateway drains first.
        assert "Before=g.service" in props and "After=g.service" not in props
        assert "TimeoutStopSec=10s" in props
        assert f"MemoryMax={123 * 1024 ** 2}" in props
        assert "--slice=hermes-gateways.slice" in argv[:argv.index("--")]


class TestManagedWorkerScopeArgv:
    def test_wraps_the_worker_in_a_gateway_bound_turn_scope(self, gateway_host):
        argv = managed_worker_scope_argv(ARGV)
        assert argv[:3] == ["/usr/bin/systemd-run", "--user", "--scope"]
        unit = argv[argv.index("--unit") + 1]
        prefix = "hermes-worker-turn-apollo-gateway-"
        assert unit.startswith(prefix) and len(unit) == len(prefix) + 8
        int(unit[len(prefix):], 16)  # the 8 hex chars the reaper's ???????? matches
        props = _properties(argv)
        assert "BindsTo=apollo-gateway.service" in props
        assert f"MemoryMax={4 * 1024 ** 3}" in props  # the per-worker bound, not the gateway's limit
        assert "--slice=hermes-gateways.slice" in argv[:argv.index("--")]
        assert argv[argv.index("--") + 1:] == ARGV

    def test_a_templated_unit_yields_a_valid_scope_name(self, gateway_host, monkeypatch):
        _cgroup(monkeypatch, "/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/gw@a.service")
        unit = (argv := managed_worker_scope_argv(ARGV))[argv.index("--unit") + 1]
        assert unit.startswith("hermes-worker-turn-gw_a-") and "@" not in unit

    def test_logs_the_decision_once_per_process(self, gateway_host, monkeypatch, caplog):
        monkeypatch.setattr(pr, "_managed_scope_decision_logged", False)
        with caplog.at_level(logging.INFO, logger=pr.logger.name):
            managed_worker_scope_argv(ARGV)
            managed_worker_scope_argv(ARGV)
        lines = [r.getMessage() for r in caplog.records if "managed turn scoping" in r.getMessage()]
        assert lines == ["managed turn scoping: on (unit=apollo-gateway.service, slice=hermes-gateways.slice)"]

    def test_logs_why_scoping_is_off(self, gateway_host, monkeypatch, caplog):
        monkeypatch.setattr(pr, "_managed_scope_decision_logged", False)
        monkeypatch.setenv("HERMES_MANAGED_WORKER_SCOPE", "0")
        with caplog.at_level(logging.INFO, logger=pr.logger.name):
            managed_worker_scope_argv(ARGV)
        assert "managed turn scoping: off: HERMES_MANAGED_WORKER_SCOPE disabled" in caplog.text

    @pytest.mark.parametrize("value", ["0", "false", "no", "off"])
    def test_operator_opt_out_keeps_the_plain_argv(self, gateway_host, monkeypatch, value):
        monkeypatch.setenv("HERMES_MANAGED_WORKER_SCOPE", value)
        assert managed_worker_scope_argv(ARGV) is ARGV

    @pytest.mark.parametrize("attr", ["_is_supervised_gateway_process", "_systemd_run_user_scope_available"])
    def test_a_failed_gate_keeps_the_plain_argv(self, gateway_host, monkeypatch, attr):
        monkeypatch.setattr(pr, attr, lambda: False)
        assert managed_worker_scope_argv(ARGV) is ARGV

    def test_non_linux_keeps_the_plain_argv(self, gateway_host, monkeypatch):
        monkeypatch.setattr(pr, "_IS_LINUX", False)
        assert managed_worker_scope_argv(ARGV) is ARGV

    @pytest.mark.parametrize("template", [
        "/system.slice/hermes-gateway.service",  # a --user scope can only bind to a user unit
        "/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/x.scope",
        "/user.slice/user-{uid}.slice/user@{uid}.service",
    ])
    def test_a_gateway_not_in_a_user_service_keeps_the_plain_argv(self, gateway_host, monkeypatch, template):
        _cgroup(monkeypatch, template)
        assert managed_worker_scope_argv(ARGV) is ARGV

    def test_an_unexpected_error_degrades_instead_of_failing_the_turn(self, gateway_host, monkeypatch):
        def boom():
            raise RuntimeError("bus exploded")

        monkeypatch.setattr(pr, "_systemd_run_user_scope_available", boom)
        assert managed_worker_scope_argv(ARGV) is ARGV


class TestOwnUserUnit:
    @pytest.mark.parametrize(("template", "expected"), [
        ("/user.slice/user-{uid}.slice/user@{uid}.service/hermes.slice/hermes-gateways.slice/g.service",
         ("g.service", "hermes-gateways.slice")),
        # ExecStopPost of a Delegate=yes unit runs in its .control subgroup.
        ("/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/g.service/.control", ("g.service", "app.slice")),
        ("/user.slice/user-{uid}.slice/user@{uid}.service/g.service", ("g.service", None)),
        ("/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/x.scope", None),
        ("/system.slice/g.service", None),
    ])
    def test_unit_and_parent_slice(self, monkeypatch, template, expected):
        _cgroup(monkeypatch, template)
        assert cgroup_cleanup.own_user_unit() == expected


class TestWorkerSpawnArgvEnv:
    def test_unscoped_spawn_keeps_the_owner_env_untouched(self, monkeypatch):
        from gateway import session_managed_worker as smw

        monkeypatch.setattr(pr, "managed_worker_scope_argv", lambda argv: argv)
        argv, env = smw._worker_argv_env(None)
        assert argv == [sys.executable, "-m", "agent.managed_worker"]
        assert env is None  # None still means "inherit the process env"

    def test_scoped_spawn_carries_the_user_bus(self, monkeypatch):
        from gateway import session_managed_worker as smw

        monkeypatch.setattr(pr, "managed_worker_scope_argv", lambda argv: ["/usr/bin/systemd-run", "--", *argv])
        monkeypatch.setattr(pr, "systemd_user_bus_env", lambda base: {**(base or {}), "DBUS_SESSION_BUS_ADDRESS": "x"})
        argv, env = smw._worker_argv_env({"HERMES_HOME": "/h"})
        assert argv[0] == "/usr/bin/systemd-run" and argv[-1] == "agent.managed_worker"
        assert env == {"HERMES_HOME": "/h", "DBUS_SESSION_BUS_ADDRESS": "x"}
