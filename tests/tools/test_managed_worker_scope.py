"""Managed turn workers run in their own systemd scope, bound to the gateway unit.

A gateway turn runs in an ``agent.managed_worker`` child. That child is not the gateway PID, so
``foreground_scope_argv`` declines to scope its commands, and every pytest / build / background
job a turn started used to land in the gateway's own cgroup (page cache filling it until
memory.high throttled the gateway). ``managed_worker_scope_argv`` moves the worker, and so its
whole subtree, into a ``hermes-worker-turn-*`` scope at spawn. These tests pin the wrapper, the
lifetime binding to the gateway unit, every degrade-to-plain-argv path, and the reaper that
replaces the SIGKILL a restart used to deliver through the shared service cgroup.
"""

import subprocess
import sys

import pytest

import tools.process_registry as pr
from tools.process_registry import (
    _systemd_scope_argv,
    managed_worker_scope_argv,
    managed_worker_scope_failed,
    reap_orphaned_turn_scopes,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only: systemd scopes")

USER_UNIT_CGROUP = "/user.slice/user-{uid}.slice/user@{uid}.service/hermes.slice/hermes-gateways.slice/apollo-gateway.service"
ARGV = [sys.executable, "-m", "agent.managed_worker"]
_REAL_USER_UNIT_ACTIVE = pr._user_unit_active


def _properties(argv):
    return [argv[index + 1] for index, value in enumerate(argv[:-1]) if value == "--property"]


@pytest.fixture
def gateway_host(monkeypatch):
    """A supervised gateway in a user unit with working ``systemd-run --user --scope``."""
    import os

    monkeypatch.delenv("HERMES_MANAGED_WORKER_SCOPE", raising=False)
    monkeypatch.setattr(pr, "_IS_LINUX", True)
    monkeypatch.setattr(pr, "_is_supervised_gateway_process", lambda: True)
    monkeypatch.setattr(pr, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(pr, "_own_cgroup_v2_path", lambda: USER_UNIT_CGROUP.format(uid=os.getuid()))
    monkeypatch.setattr(pr, "_worker_memory_max_bytes", lambda: 4 * 1024 ** 3)
    monkeypatch.setattr(pr, "_user_unit_active", lambda unit: True)
    monkeypatch.setattr(pr, "_MANAGED_WORKER_SCOPE_SUSPENDED_UNTIL", 0.0)
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")


class TestScopeArgvBinding:
    def test_unbound_scope_argv_is_unchanged(self):
        """The fg/background callers pass no binding: their argv must not grow new properties."""
        props = _properties(_systemd_scope_argv("/usr/bin/systemd-run", "hermes-worker-x", "true"))
        assert not any(p.split("=", 1)[0] in {"BindsTo", "Before", "After", "TimeoutStopSec"} for p in props)
        assert not any(a.startswith("--slice") for a in _systemd_scope_argv("/usr/bin/systemd-run", "x", "true"))

    def test_slice_places_the_scope_in_that_slice(self):
        argv = _systemd_scope_argv("/usr/bin/systemd-run", "x", "true", slice="hermes-gateways.slice")
        assert "--slice=hermes-gateways.slice" in argv[:argv.index("--")]

    def test_bound_scope_stops_after_the_unit_it_is_bound_to(self):
        props = _properties(_systemd_scope_argv(
            "/usr/bin/systemd-run", "hermes-worker-x", "true", bind_to="g.service", memory_max=123 * 1024 ** 2))
        assert "BindsTo=g.service" in props
        # Before= (not After=): stop order is reversed, so the gateway drains first.
        assert "Before=g.service" in props and "After=g.service" not in props
        assert "TimeoutStopSec=10s" in props
        assert f"MemoryMax={123 * 1024 ** 2}" in props


class TestManagedWorkerScopeArgv:
    def test_wraps_the_worker_in_a_gateway_bound_turn_scope(self, gateway_host):
        argv = managed_worker_scope_argv(ARGV, unit_suffix="turn-1-abc")
        assert argv[:3] == ["/usr/bin/systemd-run", "--user", "--scope"]
        assert argv[argv.index("--unit") + 1] == "hermes-worker-turn-1-abc"
        props = _properties(argv)
        assert "BindsTo=apollo-gateway.service" in props
        assert f"MemoryMax={4 * 1024 ** 3}" in props  # the per-worker bound, not the gateway's whole limit
        # The gateways' slice envelope bounds all turns together, not app.slice (no shared cap).
        assert "--slice=hermes-gateways.slice" in argv[:argv.index("--")]
        assert argv[argv.index("--") + 1:] == ARGV

    def test_a_unit_directly_under_the_user_manager_gets_no_slice(self, gateway_host, monkeypatch):
        import os

        uid = os.getuid()
        monkeypatch.setattr(pr, "_own_cgroup_v2_path", lambda: f"/user.slice/user-{uid}.slice/user@{uid}.service/g.service")
        argv = managed_worker_scope_argv(ARGV, unit_suffix="t")
        assert argv is not ARGV and not any(a.startswith("--slice") for a in argv)

    def test_a_bound_unit_that_is_not_active_keeps_the_plain_argv(self, gateway_host, monkeypatch):
        """A deactivating gateway (KillMode=mixed drain) would stop a BindsTo= scope at once."""
        seen = []
        monkeypatch.setattr(pr, "_user_unit_active", lambda unit: seen.append(unit) or False)
        assert managed_worker_scope_argv(ARGV, unit_suffix="t") is ARGV
        assert seen == ["apollo-gateway.service"]

    def test_a_scoped_worker_dying_before_hello_suspends_scoping_for_one_ttl(self, gateway_host, monkeypatch):
        clock = [1000.0]
        monkeypatch.setattr(pr.time, "monotonic", lambda: clock[0])
        lost = []
        monkeypatch.setattr(pr, "scoped_spawn_lost_user_bus", lambda env: lost.append(env) or False)
        managed_worker_scope_failed({"DBUS_SESSION_BUS_ADDRESS": "unix:path=/x"})
        assert lost == [{"DBUS_SESSION_BUS_ADDRESS": "unix:path=/x"}]  # a lost bus also flips the shared probe
        assert managed_worker_scope_argv(ARGV, unit_suffix="t") is ARGV
        clock[0] += pr._SYSTEMD_SCOPE_PROBE_TTL_SECONDS + 1
        assert managed_worker_scope_argv(ARGV, unit_suffix="t") is not ARGV

    def test_each_turn_gets_the_per_worker_bound_not_the_gateway_limit(self, gateway_host, monkeypatch):
        """N concurrent turns must not each be allowed the gateway's whole memory.max."""
        monkeypatch.setattr(pr, "_worker_memory_max_bytes", lambda: 777)
        props = _properties(managed_worker_scope_argv(ARGV, unit_suffix="t"))
        assert [p for p in props if p.startswith("MemoryMax=")] == ["MemoryMax=777"]

    @pytest.mark.parametrize("value", ["0", "false", "no", "off"])
    def test_operator_opt_out_keeps_the_plain_argv(self, gateway_host, monkeypatch, value):
        monkeypatch.setenv("HERMES_MANAGED_WORKER_SCOPE", value)
        assert managed_worker_scope_argv(ARGV, unit_suffix="t") is ARGV

    def test_not_the_supervised_gateway_keeps_the_plain_argv(self, gateway_host, monkeypatch):
        monkeypatch.setattr(pr, "_is_supervised_gateway_process", lambda: False)
        assert managed_worker_scope_argv(ARGV, unit_suffix="t") is ARGV

    def test_no_user_scope_support_keeps_the_plain_argv(self, gateway_host, monkeypatch):
        monkeypatch.setattr(pr, "_systemd_run_user_scope_available", lambda: False)
        assert managed_worker_scope_argv(ARGV, unit_suffix="t") is ARGV

    def test_system_unit_gateway_is_never_bound_by_the_user_manager(self, gateway_host, monkeypatch):
        """BindsTo= on a --user scope names a user unit; a system unit name would stop it at once."""
        monkeypatch.setattr(pr, "_own_cgroup_v2_path", lambda: "/system.slice/hermes-gateway.service")
        assert managed_worker_scope_argv(ARGV, unit_suffix="t") is ARGV

    def test_a_gateway_not_in_a_service_unit_keeps_the_plain_argv(self, gateway_host, monkeypatch):
        import os

        monkeypatch.setattr(pr, "_own_cgroup_v2_path",
                            lambda: f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/x.scope")
        assert managed_worker_scope_argv(ARGV, unit_suffix="t") is ARGV

    def test_non_linux_keeps_the_plain_argv(self, gateway_host, monkeypatch):
        monkeypatch.setattr(pr, "_IS_LINUX", False)
        assert managed_worker_scope_argv(ARGV, unit_suffix="t") is ARGV

    def test_an_unexpected_error_degrades_instead_of_failing_the_turn(self, gateway_host, monkeypatch):
        def boom():
            raise RuntimeError("bus exploded")

        monkeypatch.setattr(pr, "_systemd_run_user_scope_available", boom)
        assert managed_worker_scope_argv(ARGV, unit_suffix="t") is ARGV


class TestWorkerSpawnArgvEnv:
    def test_unscoped_spawn_keeps_the_owner_env_untouched(self, monkeypatch):
        from gateway import session_managed_worker as smw

        monkeypatch.setattr(pr, "managed_worker_scope_argv", lambda argv, **_: argv)
        argv, env, scoped = smw._worker_argv_env(None)
        assert argv == [sys.executable, "-m", "agent.managed_worker"]
        assert env is None  # None still means "inherit the process env"
        assert scoped is False

    def test_scoped_spawn_carries_the_user_bus(self, monkeypatch):
        from gateway import session_managed_worker as smw

        monkeypatch.setattr(pr, "managed_worker_scope_argv", lambda argv, **kw: ["/usr/bin/systemd-run", "--", *argv])
        monkeypatch.setattr(pr, "systemd_user_bus_env", lambda base: {**(base or {}), "DBUS_SESSION_BUS_ADDRESS": "x"})
        argv, env, scoped = smw._worker_argv_env({"HERMES_HOME": "/h"})
        assert argv[0] == "/usr/bin/systemd-run" and argv[-1] == "agent.managed_worker"
        assert env == {"HERMES_HOME": "/h", "DBUS_SESSION_BUS_ADDRESS": "x"}
        assert scoped is True


class TestUserUnitActive:
    @pytest.mark.parametrize(("state", "rc", "expected"), [
        ("active", 0, True), ("deactivating", 0, False), ("inactive", 0, False), ("", 1, False)])
    def test_only_an_active_unit_qualifies(self, monkeypatch, state, rc, expected):
        calls = []

        def fake_run(argv, **kwargs):
            calls.append((argv, kwargs))
            return subprocess.CompletedProcess(argv, rc, state + "\n", "")

        monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr(pr, "systemd_user_bus_env", lambda base=None: {"DBUS_SESSION_BUS_ADDRESS": "b"})
        monkeypatch.setattr(pr.subprocess, "run", fake_run)
        assert pr._user_unit_active("g.service") is expected
        argv, kwargs = calls[0]
        assert argv == ["/usr/bin/systemctl", "--user", "show", "g.service", "-p", "ActiveState", "--value"]
        assert kwargs["check"] is False and kwargs["timeout"] <= 5
        assert kwargs["env"] == {"DBUS_SESSION_BUS_ADDRESS": "b"}

    def test_a_systemctl_timeout_degrades_the_spawn(self, gateway_host, monkeypatch):
        monkeypatch.setattr(pr, "_user_unit_active", _REAL_USER_UNIT_ACTIVE)

        def boom(*a, **k):
            raise subprocess.TimeoutExpired("systemctl", 3)

        monkeypatch.setattr(pr.subprocess, "run", boom)
        assert managed_worker_scope_argv(ARGV, unit_suffix="t") is ARGV


class TestOwnParentSlice:
    @pytest.mark.parametrize(("template", "expected"), [
        ("/user.slice/user-{uid}.slice/user@{uid}.service/hermes.slice/hermes-gateways.slice/g.service",
         "hermes-gateways.slice"),
        ("/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/g.service", "app.slice"),
        ("/user.slice/user-{uid}.slice/user@{uid}.service/g.service", None),
        ("/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/x.scope", None),
        ("/system.slice/g.service", None),
    ])
    def test_parent_slice_of_the_service_leaf(self, monkeypatch, template, expected):
        import os

        monkeypatch.setattr(pr, "_own_cgroup_v2_path", lambda: template.format(uid=os.getuid()))
        assert pr._own_parent_slice() == expected


class TestReapOrphanedTurnScopes:
    def _fake_systemctl(self, monkeypatch, scopes):
        """``scopes``: name -> BindsTo value. Records the names that were SIGKILLed."""
        killed = []

        def fake_run(argv, **kwargs):
            verb = argv[2]
            if verb == "list-units":
                out = "".join(f"{name} loaded active running Scope\n" for name in scopes)
                return subprocess.CompletedProcess(argv, 0, out, "")
            if verb == "show":
                names = argv[3:argv.index("-p")]
                out = "\n".join(f"Id={name}\nBindsTo={scopes[name]}\n" for name in names)
                return subprocess.CompletedProcess(argv, 0, out, "")
            if verb == "kill":
                killed.append(argv[-1])
                return subprocess.CompletedProcess(argv, 0, "", "")
            raise AssertionError(argv)

        monkeypatch.setattr(pr, "_IS_LINUX", True)
        monkeypatch.setattr(pr.subprocess, "run", fake_run)
        monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr(pr, "systemd_user_bus_env", lambda base=None: {})
        return killed

    def test_reaps_only_this_units_turns_from_earlier_instances(self, monkeypatch):
        killed = self._fake_systemctl(monkeypatch, {
            "hermes-worker-turn-100-aa.scope": "apollo-gateway.service",    # previous apollo instance
            "hermes-worker-turn-200-bb.scope": "apollo-gateway.service",    # this instance: spared
            "hermes-worker-turn-300-cc.scope": "hermes-gateway.service",    # sibling gateway: spared
            "hermes-worker-fg-100-dd.scope": "apollo-gateway.service",      # not a turn scope: spared
        })
        assert reap_orphaned_turn_scopes("apollo-gateway.service", keep_pid=200) == 1
        assert killed == ["hermes-worker-turn-100-aa.scope"]

    def test_after_the_gateway_exited_every_bound_turn_is_reaped(self, monkeypatch):
        killed = self._fake_systemctl(monkeypatch, {
            "hermes-worker-turn-100-aa.scope": "apollo-gateway.service",
            "hermes-worker-turn-200-bb.scope": "apollo-gateway.service",
        })
        assert reap_orphaned_turn_scopes("apollo-gateway.service") == 2
        assert sorted(killed) == ["hermes-worker-turn-100-aa.scope", "hermes-worker-turn-200-bb.scope"]

    def test_never_raises_when_systemctl_fails(self, monkeypatch):
        monkeypatch.setattr(pr, "_IS_LINUX", True)
        monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")

        def boom(*a, **k):
            raise subprocess.TimeoutExpired("systemctl", 10)

        monkeypatch.setattr(pr.subprocess, "run", boom)
        assert reap_orphaned_turn_scopes("apollo-gateway.service") == 0

    def test_without_a_unit_nothing_is_touched(self, monkeypatch):
        monkeypatch.setattr(pr, "_IS_LINUX", True)
        monkeypatch.setattr(pr, "_own_user_service_unit", lambda: None)
        monkeypatch.setattr(pr.subprocess, "run", lambda *a, **k: pytest.fail("must not call systemctl"))
        assert reap_orphaned_turn_scopes() == 0
