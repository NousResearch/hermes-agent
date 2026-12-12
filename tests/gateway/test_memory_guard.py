"""The gateway memory-pressure guard (incident t_0deb97a1 step 2, card t_fd4b6abb).

The scoped-spawn leg (#176) contains jobs that go through the process registry.
This is the backstop for everything else that shares ``hermes-gateway.service``'s
cgroup: a sweep launched from an outer shell that never touches the registry, the
exact re-trigger at 17:16 UTC that filled the gateway unit to 44 GiB while every
isolation check believed the box was contained.

These unit tests build the outage against a synthetic procfs/cgroup tree and a
fake clock — no systemd, no real memory — and pin the contract:

* measure the WHOLE cgroup (memory.current vs high/max, the memory.events ``high``
  counter, PSI some/full avg10/avg60), not the gateway's own RSS;
* attribute per-PID growth and name the largest offender;
* escalate with hysteresis: sustained breach -> WARN, continued growth -> KILL the
  largest offender that is not the gateway and not a protected child, then cool
  down (no flapping);
* page only on sustained host memory PSI (swap thrash), never on a single reading.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from gateway.agent_cache_pressure import (
    CgroupPressure,
    PsiStat,
    read_cgroup_pressure,
    read_psi,
)
from gateway.memory_guard import (
    ACTION_KILL,
    ACTION_NONE,
    ACTION_PAGE,
    ACTION_WARN,
    GUARD_UNIT_NAME,
    GuardDecision,
    GrowthTracker,
    MemoryGuard,
    MemoryGuardConfig,
    ProcessSample,
    resolve_memory_guard_config,
    start_memory_guard,
    start_memory_guard_for_runner,
)


# --- synthetic /proc + /sys/fs/cgroup fixtures -------------------------------


class Procfs:
    """A fake ``/proc`` and cgroup directory the guard's readers are pointed at."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.cgroup = root / "cgroup.slice"
        self.cgroup.mkdir(parents=True, exist_ok=True)
        self.proc = root / "proc"
        self.proc.mkdir(parents=True, exist_ok=True)

    def memory(self, *, current=None, high=None, maximum=None, high_events=0) -> None:
        if current is not None:
            (self.cgroup / "memory.current").write_text(f"{current}\n")
        (self.cgroup / "memory.high").write_text(
            "max\n" if high is None else f"{high}\n")
        (self.cgroup / "memory.max").write_text(
            "max\n" if maximum is None else f"{maximum}\n")
        (self.cgroup / "memory.events").write_text(
            "low 0\nhigh " + str(high_events) + "\nmax 0\noom 0\noom_kill 0\n")

    def procs(self, pids) -> None:
        (self.cgroup / "cgroup.procs").write_text(
            "\n".join(str(p) for p in pids) + "\n")

    def process(self, pid: int, *, rss_kib: int, name: str = "runaway") -> None:
        d = self.proc / str(pid)
        d.mkdir(parents=True, exist_ok=True)
        (d / "status").write_text(
            f"Name:\t{name}\nState:\tR (running)\nVmRSS:\t{rss_kib} kB\n")

    def psi(self, *, some10=0.0, some60=0.0, full10=0.0, full60=0.0) -> Path:
        p = self.root / "pressure_memory"
        p.write_text(
            f"some avg10={some10:.2f} avg60={some60:.2f} avg300=0.00 total=0\n"
            f"full avg10={full10:.2f} avg60={full60:.2f} avg300=0.00 total=0\n")
        return p


# --- config ------------------------------------------------------------------


class TestConfig:
    def test_absent_block_uses_safe_defaults(self):
        cfg = resolve_memory_guard_config({})
        assert cfg.enabled is True
        assert cfg.sustain_secs >= 240  # ~300s sustained, per the card
        assert cfg.cooloff_secs >= cfg.sustain_secs  # no flapping
        assert cfg.kill_enabled is True

    def test_all_keys_are_honoured(self):
        cfg = resolve_memory_guard_config({
            "gateway": {"memory_guard": {
                "enabled": False,
                "interval_secs": 5,
                "sustain_secs": 60,
                "cooloff_secs": 90,
                "high_ratio": 0.95,
                "grow_margin_mb": 4,
                "kill_enabled": False,
                "page_enabled": False,
                "psi_full_avg60_page": 42.0,
                "scope_memory_low_mb": 128,
                "cpu_weight": 200,
            }}})
        assert cfg.enabled is False
        assert cfg.interval_secs == 5
        assert cfg.sustain_secs == 60
        assert cfg.cooloff_secs == 90
        assert cfg.high_ratio == pytest.approx(0.95)
        assert cfg.grow_margin_mb == 4
        assert cfg.kill_enabled is False
        assert cfg.page_enabled is False
        assert cfg.psi_full_avg60_page == pytest.approx(42.0)
        assert cfg.scope_memory_low_mb == 128
        assert cfg.cpu_weight == 200

    def test_garbage_falls_back_to_defaults(self):
        cfg = resolve_memory_guard_config(
            {"gateway": {"memory_guard": {"interval_secs": "soon", "sustain_secs": -9}}})
        assert cfg.interval_secs > 0
        assert cfg.sustain_secs > 0

    def test_enabled_string_off_disables(self):
        assert resolve_memory_guard_config(
            {"gateway": {"memory_guard": {"enabled": "off"}}}).enabled is False


# --- whole-cgroup measurement (extend agent_cache_pressure) ------------------


class TestReadCgroupPressure:
    def test_reads_current_high_max_and_high_counter(self, tmp_path):
        fs = Procfs(tmp_path)
        fs.memory(current=44 * 1024**3, high=41 * 1024**3, maximum=45 * 1024**3,
                  high_events=7)
        p = read_cgroup_pressure(fs.cgroup)
        assert isinstance(p, CgroupPressure)
        assert p.current == 44 * 1024**3
        assert p.high == 41 * 1024**3
        assert p.maximum == 45 * 1024**3
        assert p.high_events == 7
        assert p.over_high() is True  # 44 >= 41

    def test_high_max_means_no_cap(self, tmp_path):
        fs = Procfs(tmp_path)
        fs.memory(current=100, high=None, maximum=None)
        p = read_cgroup_pressure(fs.cgroup)
        assert p.high is None and p.maximum is None
        assert p.over_high() is False  # uncapped -> never a breach

    def test_over_high_honours_ratio_headroom(self, tmp_path):
        fs = Procfs(tmp_path)
        fs.memory(current=40 * 1024**3, high=41 * 1024**3)
        p = read_cgroup_pressure(fs.cgroup)
        assert p.over_high(1.0) is False
        assert p.over_high(0.95) is True  # 40 >= 41*0.95

    def test_missing_dir_degrades_to_empty_reading(self, tmp_path):
        p = read_cgroup_pressure(tmp_path / "nope")
        assert p.current is None
        assert p.over_high() is False


class TestReadPsi:
    def test_parses_some_and_full_avg(self, tmp_path):
        fs = Procfs(tmp_path)
        path = fs.psi(some10=12.5, some60=30.0, full10=5.0, full60=55.25)
        psi = read_psi(path)
        assert isinstance(psi, PsiStat)
        assert psi.some_avg10 == pytest.approx(12.5)
        assert psi.some_avg60 == pytest.approx(30.0)
        assert psi.full_avg10 == pytest.approx(5.0)
        assert psi.full_avg60 == pytest.approx(55.25)

    def test_missing_file_returns_none(self, tmp_path):
        assert read_psi(tmp_path / "absent") is None


# --- per-PID attribution -----------------------------------------------------


class TestAttribution:
    def test_growth_ranks_the_fastest_grower_first(self):
        t = GrowthTracker()
        t.observe_baseline([
            ProcessSample(pid=10, rss_bytes=100, name="gw"),
            ProcessSample(pid=20, rss_bytes=100, name="sweep"),
        ], now=0.0)
        t.observe([
            ProcessSample(pid=10, rss_bytes=110, name="gw"),
            ProcessSample(pid=20, rss_bytes=900, name="sweep"),
        ], now=10.0)
        top = t.top_growth(min_bytes=1)
        assert top[0][0].pid == 20
        assert top[0][1] == 800  # growth bytes
        assert top[1][0].pid == 10

    def test_shrinking_process_is_not_an_offender(self):
        t = GrowthTracker()
        t.observe_baseline([ProcessSample(pid=20, rss_bytes=1000, name="x")], now=0.0)
        t.observe([ProcessSample(pid=20, rss_bytes=200, name="x")], now=10.0)
        assert t.top_growth(min_bytes=1) == []

    def test_growth_below_margin_is_ignored(self):
        t = GrowthTracker()
        t.observe_baseline([ProcessSample(pid=20, rss_bytes=1000, name="x")], now=0.0)
        t.observe([ProcessSample(pid=20, rss_bytes=1050, name="x")], now=10.0)
        assert t.top_growth(min_bytes=100) == []


# --- hysteresis decision state machine ---------------------------------------


def _guard(**over):
    base = {"sustain_secs": 300, "cooloff_secs": 600, "interval_secs": 10,
            "high_ratio": 1.0, "grow_margin_mb": 0}
    base.update(over)
    cfg = resolve_memory_guard_config({"gateway": {"memory_guard": base}})
    return MemoryGuard(cfg, gateway_pid=1)


def _over(high=100_000):
    return CgroupPressure(path="c", current=high + 1, high=high, maximum=None,
                          high_events=1)


def _under(high=100_000):
    return CgroupPressure(path="c", current=high // 2, high=high, maximum=None,
                          high_events=1)


class TestHysteresis:
    def test_brief_breaches_never_act(self):
        g = _guard()
        # oscillate across the threshold without ever staying 300s -> never act.
        now = 0.0
        for _ in range(10):
            d = g.evaluate(_over(), None, [ProcessSample(20, 5000, "sweep")], now)
            assert d.action == ACTION_NONE
            d = g.evaluate(_under(), None, [ProcessSample(20, 100, "sweep")], now + 100)
            assert d.action == ACTION_NONE
            now += 200

    def test_sustained_breach_warns_then_kills_then_cooldown(self):
        g = _guard()
        gw = ProcessSample(1, 1000, "gateway")  # protected by pid (gateway_pid=1)
        # t=0: breach begins, growth baseline taken.
        assert g.evaluate(_over(), None, [gw, ProcessSample(20, 5000, "sweep")],
                          0.0).action == ACTION_NONE
        # t=299: not yet sustained.
        assert g.evaluate(_over(), None, [gw, ProcessSample(20, 5000, "sweep")],
                          299.0).action == ACTION_NONE
        # t=300: sustained -> WARN naming the offender (pid 20, not the gateway).
        w = g.evaluate(_over(), None, [gw, ProcessSample(20, 6000, "sweep")], 300.0)
        assert w.action == ACTION_WARN
        assert w.offender is not None and w.offender.pid == 20
        assert w.growth_bytes == 1000  # 6000-5000 since the breach-start baseline
        # growth continues a sustain window later -> KILL the largest offender.
        k = g.evaluate(_over(), None, [gw, ProcessSample(20, 9000, "sweep")], 600.0)
        assert k.action == ACTION_KILL
        assert k.offender.pid == 20
        # cooloff (600s from the kill at t=600): a continued breach does not
        # re-fire inside it (no flapping).
        assert g.evaluate(_over(), None, [gw, ProcessSample(20, 9000, "sweep")],
                          700.0).action == ACTION_NONE
        assert g.evaluate(_over(), None, [gw, ProcessSample(20, 9000, "sweep")],
                          1199.0).action == ACTION_NONE
        # once the cooloff elapses the ladder re-arms and warns again.
        assert g.evaluate(_over(), None, [gw, ProcessSample(20, 12000, "sweep")],
                          1201.0).action == ACTION_WARN

    def test_only_protected_processes_grow_never_kills(self):
        g = _guard()
        prot = {2}  # gateway (1) is always protected; 2 is a supervised child
        # Sustained breach where only protected processes exist: warn, never kill.
        assert g.evaluate(_over(), None,
                          [ProcessSample(1, 1000, "gateway"),
                           ProcessSample(2, 2000, "child")], 0.0,
                          protected_pids=prot).action == ACTION_NONE
        w = g.evaluate(_over(), None,
                       [ProcessSample(1, 2000, "gateway"),
                        ProcessSample(2, 99000, "child")], 300.0,
                       protected_pids=prot)
        assert w.action == ACTION_WARN and w.offender is None  # nothing unprotected grew
        assert g.evaluate(_over(), None,
                          [ProcessSample(1, 2000, "gateway"),
                           ProcessSample(2, 199000, "child")], 600.0,
                          protected_pids=prot).action == ACTION_WARN  # still nothing to kill

    def test_unprotected_runaway_becomes_the_kill_target(self):
        g = _guard()
        prot = {2}
        g.evaluate(_over(), None, [ProcessSample(1, 1000, "gateway")], 0.0,
                   protected_pids=prot)
        assert g.evaluate(_over(), None,
                          [ProcessSample(1, 1000, "gateway"),
                           ProcessSample(30, 60000, "runaway")], 300.0,
                          protected_pids=prot).action == ACTION_WARN
        k = g.evaluate(_over(), None,
                       [ProcessSample(1, 1000, "gateway"),
                        ProcessSample(30, 160000, "runaway")], 600.0,
                       protected_pids=prot)
        assert k.action == ACTION_KILL and k.offender.pid == 30

    def test_kill_disabled_caps_at_warn(self):
        g = _guard(kill_enabled=False)
        gw = ProcessSample(1, 1000, "gateway")
        g.evaluate(_over(), None, [gw, ProcessSample(20, 5000, "sweep")], 0.0)
        g.evaluate(_over(), None, [gw, ProcessSample(20, 6000, "sweep")], 300.0)
        d = g.evaluate(_over(), None, [gw, ProcessSample(20, 9000, "sweep")], 600.0)
        assert d.action == ACTION_WARN  # warn repeats, never kills
        assert d.offender.pid == 20

    def test_disabling_kill_never_yields_kill(self):
        g = _guard(kill_enabled=False)
        assert g.evaluate(_over(), None, [ProcessSample(20, 10**9, "x")], 0.0).action \
            == ACTION_NONE



class TestPaging:
    def test_single_high_psi_reading_does_not_page(self):
        g = _guard()
        psi = PsiStat(90.0, 80.0, 80.0, 70.0)  # over default threshold immediately
        assert g.evaluate(_under(), psi, [], 0.0).action == ACTION_NONE

    def test_sustained_host_psi_pages_once(self):
        g = _guard()
        psi = PsiStat(90.0, 80.0, 80.0, 70.0)
        assert g.evaluate(_under(), psi, [], 0.0).action == ACTION_NONE
        d = g.evaluate(_under(), psi, [], 300.0)
        assert d.action == ACTION_PAGE
        # latched: repeated high PSI does not page every tick (spam).
        assert g.evaluate(_under(), psi, [], 360.0).action == ACTION_NONE
        # pressure relieved -> latch resets -> a later episode can page again.
        assert g.evaluate(_under(), PsiStat(0, 0, 0, 1.0), [], 700.0).action \
            == ACTION_NONE
        assert g.evaluate(_under(), psi, [], 1000.0).action == ACTION_NONE
        assert g.evaluate(_under(), psi, [], 1300.0).action == ACTION_PAGE

    def test_page_disabled(self):
        g = _guard(page_enabled=False)
        psi = PsiStat(90.0, 80.0, 80.0, 70.0)
        g.evaluate(_under(), psi, [], 0.0)
        assert g.evaluate(_under(), psi, [], 400.0).action == ACTION_NONE


# ---------------------------------------------------------------------------
# spawn gating (the boot-safety contract)
# ---------------------------------------------------------------------------

class TestSpawnGating:
    """``start_memory_guard`` must no-op (never error, never spawn) on every box
    where the guard cannot do its job. The gates are pure logic and the spawn is
    injectable, so the whole decision table runs here; only the real
    systemd-run invocation needs the e2e file."""

    RAW_ON = {"gateway": {"memory_guard": {}}}

    def _capped(self, monkeypatch, high=2 * 1024 ** 3):
        monkeypatch.setattr("shutil.which", lambda _exe: "/usr/bin/systemd-run")
        monkeypatch.setattr("gateway.memory_guard.cgroup_dir_for_pid",
                            lambda _pid, _root="/proc": Path("/sys/fs/cgroup/user.slice"))
        monkeypatch.setattr("gateway.memory_guard.read_cgroup_pressure",
                            lambda path: CgroupPressure(str(path), 1024 ** 3, high, high))

    def test_disabled_config_never_spawns(self, monkeypatch):
        spawned = []
        cfg = {"gateway": {"memory_guard": {"enabled": False}}}
        assert start_memory_guard(cfg, spawn=spawned.append) is None
        assert spawned == []

    def test_missing_systemd_run_does_not_spawn(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda _exe: None)
        spawned = []
        assert start_memory_guard(self.RAW_ON, spawn=spawned.append) is None
        assert spawned == []

    def test_unresolvable_cgroup_does_not_spawn(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda _exe: "/usr/bin/systemd-run")
        monkeypatch.setattr("gateway.memory_guard.cgroup_dir_for_pid", lambda _pid, _r="/proc": None)
        spawned = []
        assert start_memory_guard(self.RAW_ON, spawn=spawned.append) is None
        assert spawned == []

    def test_uncapped_cgroup_does_not_spawn(self, monkeypatch):
        # No memory.high/max on this unit: nothing to police, no unit-OOM to
        # prevent. A dev box or plain container stays exactly as it was.
        monkeypatch.setattr("shutil.which", lambda _exe: "/usr/bin/systemd-run")
        monkeypatch.setattr("gateway.memory_guard.cgroup_dir_for_pid",
                            lambda _pid, _root="/proc": Path("/sys/fs/cgroup"))
        monkeypatch.setattr("gateway.memory_guard.read_cgroup_pressure",
                            lambda path: CgroupPressure(str(path), 1024 ** 3, None, None))
        spawned = []
        assert start_memory_guard(self.RAW_ON, spawn=spawned.append) is None
        assert spawned == []

    def test_already_active_unit_is_join_not_error(self, monkeypatch):
        # A gateway restart re-runs the boot leg while Restart=always has already
        # respawned the old guard: systemd-run refuses (unit exists), and that is
        # SUCCESS -- exactly one guard unit per machine.
        self._capped(monkeypatch)
        monkeypatch.setattr("gateway.memory_guard._user_unit_is_active", lambda _unit: True)
        calls = []

        def fake_spawn(argv):
            calls.append(argv)
            return subprocess.CompletedProcess(argv, 1, "", "Failed to create unit: file exists")

        assert start_memory_guard(self.RAW_ON, spawn=fake_spawn) == GUARD_UNIT_NAME

    def test_failed_spawn_without_active_unit_is_none(self, monkeypatch):
        self._capped(monkeypatch)
        monkeypatch.setattr("gateway.memory_guard._user_unit_is_active", lambda _unit: False)

        def fake_spawn(argv):
            return subprocess.CompletedProcess(argv, 1, "", "Transaction is destructive.")

        assert start_memory_guard(self.RAW_ON, spawn=fake_spawn) is None

    def test_argv_carries_protection_identity_and_target(self, monkeypatch):
        self._capped(monkeypatch)
        calls = []
        unit = start_memory_guard(self.RAW_ON, spawn=calls.append)
        assert unit == GUARD_UNIT_NAME
        argv = calls[0]
        assert argv[:2] == ["systemd-run", "--user"]
        assert f"--unit={GUARD_UNIT_NAME}" in argv and "--collect" in argv
        # The whole point of option (a): the guard keeps a memory floor and CPU
        # share while the gateway's cgroup is dying, and cannot be swapped out
        # (the Dec 6 incident showed swapped-out protectors cannot act).
        assert "--property=MemorySwapMax=0" in argv
        assert any(a.startswith("--property=MemoryLow=") for a in argv)
        assert any(a.startswith("--property=CPUWeight=") for a in argv)
        assert "--property=Restart=always" in argv
        assert argv[-3:] == [sys.executable, "-m", "gateway.memory_guard"]
        setenvs = [a for a in argv if a.startswith("--setenv=")]
        assert any(a.startswith("--setenv=HERMES_GUARD_CGROUP=") for a in setenvs)
        assert any(a.startswith("--setenv=HERMES_GUARD_GATEWAY_PID=") for a in setenvs)
        assert any(a.startswith("--setenv=HERMES_HOME=") for a in setenvs)

    def test_for_runner_uses_raw_config_and_never_raises(self, monkeypatch):
        # The runner holds a GatewayConfig dataclass WITHOUT the raw block, so
        # the boot leg must read raw config.yaml itself (t_0deb97a1 precedent)
        # and any trouble on that leg must degrade to None, never an exception.
        seen = []

        def recorder(cfg):
            seen.append(cfg)
            return GUARD_UNIT_NAME

        monkeypatch.setattr("gateway.memory_guard.start_memory_guard", recorder)
        monkeypatch.setattr("gateway.memory_guard._load_raw_config",
                            lambda: {"gateway": {"memory_guard": {"interval_secs": 3}}})

        class _Runner:  # dataclass-like: no .get, no memory_guard block
            pass

        assert start_memory_guard_for_runner(_Runner()) == GUARD_UNIT_NAME
        assert seen == [{"gateway": {"memory_guard": {"interval_secs": 3}}}]

        def boom(_cfg):
            raise RuntimeError("systemd exploded")

        monkeypatch.setattr("gateway.memory_guard.start_memory_guard", boom)
        assert start_memory_guard_for_runner(_Runner()) is None

    def test_boot_leg_never_spawns_under_pytest(self, monkeypatch):
        """Containment pin (card t_aebdf250): the boot leg must not reach
        ``systemd-run`` while tests run.

        ``start_gateway`` runs this leg for real. With a systemd user manager
        present and its own cgroup capped, it spawns ``hermes-memory-guard.service``
        — a machine-singleton transient unit carrying ``Restart=always``. A test
        that drives the real bootstrap (the ``start_gateway`` order suites do)
        therefore leaves a kill-rung guard behind forever, pointed at a deleted
        pytest home; one was found ACTIVE on a real box. The absence of the
        ``systemd-run`` call is the containment, and this test is its pin: it is
        green by construction and goes red if
        ``tests/conftest.py::_neutralize_gateway_guard_spawn`` is removed.

        Nothing here can create a unit even in the red state: both the argv
        builder and the subprocess module are stubbed, so the failure is a
        recorded call, never a live spawn.
        """
        self._capped(monkeypatch)
        built = []

        def fake_build_argv(_cfg, **kwargs):
            built.append(kwargs)
            return ["/usr/bin/true"]

        class _NoSubprocess:
            """Module stand-in: a red run must not be able to touch systemd."""

            TimeoutExpired = subprocess.TimeoutExpired
            CompletedProcess = subprocess.CompletedProcess

            @staticmethod
            def run(argv, **_kwargs):
                return subprocess.CompletedProcess(argv, 0, "", "")

        monkeypatch.setattr("gateway.memory_guard.build_unit_argv", fake_build_argv)
        monkeypatch.setattr("gateway.memory_guard.subprocess", _NoSubprocess)
        monkeypatch.setattr("gateway.memory_guard._load_raw_config", lambda: dict(self.RAW_ON))

        assert start_memory_guard_for_runner(object()) is None
        assert built == [], (
            "the gateway boot leg built a systemd-run argv under pytest; it would "
            f"spawn {GUARD_UNIT_NAME} with Restart=always in the developer's user manager")


# ---------------------------------------------------------------------------
# docs drift (card t_fd4b6abb: docs are part of the change, not an afterthought)
# ---------------------------------------------------------------------------

CONFIG_DOCS = Path(__file__).resolve().parents[2] / "website" / "docs" / "user-guide" / "configuration.md"


def test_memory_guard_config_block_is_documented():
    """Every key of ``MemoryGuardConfig`` must appear in the Gateway Memory
    Guard section of user-guide/configuration.md. The repo has no generic
    config-docs gate, so this IS the gate: adding a key to the config class
    without documenting it (or renaming one out of the docs) fails here."""
    import dataclasses

    text = CONFIG_DOCS.read_text()
    marker = "## Gateway Memory Guard"
    assert marker in text, "website/docs/user-guide/configuration.md lost its Gateway Memory Guard section"
    section = text.split(marker, 1)[1].split("\n## ", 1)[0]
    for field in dataclasses.fields(MemoryGuardConfig):
        assert field.name in section, (
            f"gateway.memory_guard.{field.name} is not documented in the Gateway Memory Guard section")
    # The kill decision must stay honest in the docs: the candidate set is the
    # unit's cgroup.procs, and the gateway/its children are never killable.
    assert "never kills the gateway" in section
