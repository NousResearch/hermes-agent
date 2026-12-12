"""``hermes doctor`` / ``hermes status`` web-surface rows: Hermes Cloud stays quiet, ``dashboard.sessions:
legacy`` and a standalone serve/dashboard get a read-only next step, a plain gateway host stays clean, and
nothing is written or started."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from hermes_cli import serve_cutover, status
from hermes_cli.doctor_web_surface import _check_web_surface
from hermes_cli.gateway_migrate_backends import BackendItem

_UNIT = BackendItem(supervisor="systemd", running=True, pid=4242, unit="hermes-dashboard.service", scope="user",
                    this_home=True)


@pytest.fixture
def host(monkeypatch, tmp_path):
    """A self-hosted home with every probe stubbed; tests set the facts they need."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_HOSTING", raising=False)
    facts = SimpleNamespace(mode="gateway", backends=[], webapp=False, gateway=(True, True))
    monkeypatch.setattr(serve_cutover, "_sessions_mode", lambda: facts.mode)
    monkeypatch.setattr("hermes_cli.gateway_migrate_backends.collect_backends", lambda: list(facts.backends))
    monkeypatch.setattr(serve_cutover, "_webapp_enabled", lambda: facts.webapp)
    monkeypatch.setattr(serve_cutover, "_gateway_state", lambda: facts.gateway)
    monkeypatch.setattr(serve_cutover, "_unit_files_present", lambda: True)
    return facts


def _doctor(capsys):
    finding = _check_web_surface(False)
    return capsys.readouterr().out, finding


def _status_row(capsys):
    status._render_web_row(SimpleNamespace(config={}))
    return capsys.readouterr().out


def test_cloud_is_suppressed(host, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOSTING", " Nous_Cloud ")
    host.mode, host.backends = "legacy", [_UNIT]
    out, finding = _doctor(capsys)
    assert "Hermes Cloud manages the web surface" in out
    assert "legacy" not in out and "webapp" not in out and "⚠" not in out
    assert not finding.issues and not finding.manual_issues
    assert json.loads(json.dumps(serve_cutover.collect().to_dict())) == {
        "verdict": "cloud", "sessions_mode": None, "webapp_enabled": None, "gateway_installed": None,
        "gateway_running": None, "backends": [], "command": "hermes", "gateway_command": "hermes"}
    assert _status_row(capsys) == ""


def test_legacy_gets_a_hint(host, capsys):
    host.mode = "legacy"
    out, finding = _doctor(capsys)
    assert "⚠" in out and "dashboard.sessions: legacy" in out
    assert "Mobile and Desktop" in out and " webapp`" in out
    assert not finding.issues and not finding.manual_issues  # a note: doctor's exit status is unchanged
    assert serve_cutover.collect().to_dict()["verdict"] == "legacy"
    row = _status_row(capsys)
    assert row.startswith("  Web:") and "remove dashboard.sessions: legacy" in row


def test_legacy_read_from_real_config(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_HOSTING", raising=False)
    (tmp_path / "config.yaml").write_text("dashboard:\n  sessions: legacy\n")
    assert serve_cutover._sessions_mode() == "legacy"


@pytest.mark.parametrize("gateway, words", [((True, True), "gateway running"),
                                             ((False, False), " gateway install` first")])
def test_standalone_service_is_named(host, capsys, gateway, words):
    desktop = BackendItem(supervisor="desktop-local", running=True, pid=7, this_home=True)
    other_home = BackendItem(supervisor="systemd", running=True, pid=8, unit="hermes-serve@x.service",
                             this_home=False)
    host.backends, host.gateway = [_UNIT, desktop, other_home], gateway
    out, finding = _doctor(capsys)
    assert "systemd hermes-dashboard.service (running)" in out
    assert "desktop-local" not in out and "hermes-serve@x" not in out
    assert words in out and " webapp`" in out and "--apply --dry-run" in out
    assert "⚠" not in out and not finding.issues and not finding.manual_issues
    data = json.loads(json.dumps(serve_cutover.collect().to_dict()))
    assert data["verdict"] == "standalone" and [b["unit"] for b in data["backends"]] == ["hermes-dashboard.service"]
    assert "(next: `" in _status_row(capsys)


def test_legacy_mode_wins_over_a_standalone_backend(host, capsys):
    """Under legacy the standalone backend keeps sessions itself: never "sessions relayed to the gateway"."""
    host.mode, host.backends = "legacy", [_UNIT]
    out, _ = _doctor(capsys)
    assert serve_cutover.collect().verdict == "legacy" and "relayed" not in out


def test_a_profile_a_plugin_runs_elsewhere_has_no_standalone_backend(host, tmp_path):
    from hermes_cli import profiles_run_elsewhere as pre
    host.backends = [_UNIT]
    assert serve_cutover.collect().verdict == "standalone"
    pre.mark_profile_run_elsewhere("default", "sandbox-plugin", root=tmp_path)
    assert serve_cutover.collect().verdict == "clean"


def test_clean_gateway_host_is_quiet(host, capsys):
    out, finding = _doctor(capsys)
    assert out.count("\n") == 1 and "✓" in out and "gateway owns sessions" in out
    assert not finding.issues and not finding.manual_issues
    assert serve_cutover.collect().to_dict()["verdict"] == "clean"
    assert _status_row(capsys) == ""
    host.webapp = True
    assert "gateway Webapp on" in _status_row(capsys)


def test_doctor_lists_the_check():
    from hermes_cli.doctor import DOCTOR_CHECKS
    assert ("Web Surface & Sessions", _check_web_surface) in DOCTOR_CHECKS


def test_status_summary_shows_the_row_only_when_relevant(host, monkeypatch, capsys):
    from hermes_cli import model_switch
    monkeypatch.setattr(model_switch, "list_authenticated_providers", lambda **_: [])
    status.show_status(SimpleNamespace())
    assert "Web:" not in capsys.readouterr().out
    host.mode = "legacy"
    status.show_status(SimpleNamespace())
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("  Web:")]
    assert len(rows) == 1 and "dashboard.sessions: legacy" in rows[0]


def test_probes_change_nothing(monkeypatch, tmp_path, capsys):
    """Real probes against a home with legacy config: no file written, no service verb run. The home is
    first loaded the way every ``hermes`` command loads it (that seeds SOUL.md and the layout)."""
    from hermes_cli.config import load_config
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_HOSTING", raising=False)
    (tmp_path / "config.yaml").write_text("dashboard:\n  sessions: legacy\nwebapp:\n  enabled: true\n")
    load_config()
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()}
    calls = []

    def record(argv, *args, **kwargs):
        calls.append(list(argv) if isinstance(argv, (list, tuple)) else [str(argv)])
        return subprocess.CompletedProcess(argv, 1, "", "")

    monkeypatch.setattr(subprocess, "run", record)
    monkeypatch.setattr(subprocess, "check_output", lambda argv, *a, **k: (calls.append(list(argv)), "")[1])
    monkeypatch.setattr(subprocess, "Popen", lambda argv, *a, **k: (_ for _ in ()).throw(OSError("no spawn")))
    _check_web_surface(False)
    status._render_web_row(SimpleNamespace(config={}))
    capsys.readouterr()
    after = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()}
    assert after == before
    verbs = {"start", "stop", "restart", "enable", "disable", "kill", "reload", "daemon-reload", "bootout",
             "bootstrap", "load", "unload", "/Run", "/End", "/Change", "/Create", "/Delete", "install"}
    assert not [c for c in calls if verbs & set(c)]


def test_a_failing_probe_reads_as_unknown(host, monkeypatch, capsys):
    def broken():
        raise RuntimeError("no systemd here")
    monkeypatch.setattr("hermes_cli.gateway_migrate_backends.collect_backends", broken)
    monkeypatch.setattr(serve_cutover, "_gateway_state", broken)
    facts = serve_cutover.collect()
    assert (facts.verdict, facts.backends, facts.gateway_running) == ("clean", [], None)
    assert "gateway owns sessions" in _doctor(capsys)[0]


def _stopped_user_unit(**kw):
    return BackendItem(supervisor="systemd", running=False, unit="hermes-dashboard.service", scope="user",
                       state=kw.pop("state", "enabled"), **kw)


def _unit_environment(monkeypatch, env):
    """What systemd would give the stopped unit: ``Environment=`` and every ``EnvironmentFile=`` merged."""
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    monkeypatch.setattr(SystemHost, "unit_environment", lambda self, unit, scope: (dict(env), None))
    monkeypatch.setattr(SystemHost, "unit_props",
                        lambda self, unit, scope: {"ExecStart": "{ argv[]=/usr/bin/hermes dashboard ; }"})


def test_stopped_default_home_unit_without_hermes_home_counts(host, monkeypatch, tmp_path):
    """An enabled user unit naming no HERMES_HOME runs its own default home (the update notice's check)."""
    default = tmp_path / ".hermes"
    default.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(default))
    host.backends = [_stopped_user_unit()]
    _unit_environment(monkeypatch, {"HOME": str(tmp_path)})
    facts = serve_cutover.collect()
    assert facts.verdict == "standalone" and facts.backends[0]["running"] is False
    _unit_environment(monkeypatch, {"HOME": str(tmp_path / "someone-else")})
    assert serve_cutover.collect().verdict == "clean"


def test_stopped_unit_whose_environment_file_names_another_home_is_not_ours(host, monkeypatch, tmp_path):
    """Greptile P2: an EnvironmentFile= HERMES_HOME (which the report's Environment= read misses) wins."""
    default = tmp_path / ".hermes"
    default.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(default))
    host.backends = [_stopped_user_unit()]  # hermes_home None, this_home None: Environment= named no home
    _unit_environment(monkeypatch, {"HOME": str(tmp_path), "HERMES_HOME": str(tmp_path / "other")})
    assert serve_cutover.collect().verdict == "clean"
    _unit_environment(monkeypatch, {"HOME": str(tmp_path), "HERMES_HOME": str(default)})
    assert serve_cutover.collect().verdict == "standalone"


def test_stopped_unit_that_picks_a_profile_is_not_attributed(host, monkeypatch, tmp_path):
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    default = tmp_path / ".hermes"
    default.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(default))
    host.backends = [_stopped_user_unit()]
    _unit_environment(monkeypatch, {"HOME": str(tmp_path)})
    monkeypatch.setattr(SystemHost, "unit_props",
                        lambda self, unit, scope: {"ExecStart": "{ argv[]=/usr/bin/hermes -p work dashboard ; }"})
    assert serve_cutover.collect().verdict == "clean"


def test_unavailable_remote_config_reads_as_unknown(host, monkeypatch, capsys):
    """Greptile P1: ConfigBackendUnavailable is a SystemExit; it must not end doctor or status."""
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def unavailable():
        raise ConfigBackendUnavailable("remote config unreachable")
    monkeypatch.setattr(serve_cutover, "_webapp_enabled", unavailable)
    monkeypatch.setattr(serve_cutover, "_sessions_mode", unavailable)
    facts = serve_cutover.collect()
    assert (facts.verdict, facts.webapp_enabled, facts.sessions_mode) == ("clean", None, None)
    out, finding = _doctor(capsys)
    assert "gateway owns sessions" in out and not finding.issues
    assert _status_row(capsys) == ""


def test_unit_a_migration_retired_is_not_standalone(host, tmp_path):
    (tmp_path / "backend_migration.json").write_text(json.dumps({"state": "done"}))
    host.backends = [_stopped_user_unit(state="static", this_home=True)]
    assert serve_cutover.collect().verdict == "clean"
    host.backends = [_UNIT]  # a running one is still left over
    assert serve_cutover.collect().verdict == "standalone"


def _profile(tmp_path, root_config="", name="work"):
    root = tmp_path / ".hermes"
    work = root / "profiles" / name
    work.mkdir(parents=True)
    (root / "config.yaml").write_text(root_config)
    (work / "config.yaml").write_text("model:\n  default: test\n")
    return root, work


def test_multiplexed_profile_reads_the_serving_gateway(monkeypatch, tmp_path):
    from hermes_cli import gateway
    _, work = _profile(tmp_path, "webapp:\n  enabled: true\n")
    monkeypatch.setenv("HERMES_HOME", str(work))
    assert serve_cutover._webapp_enabled() is True
    snap = SimpleNamespace(running=False, service_installed=False)
    monkeypatch.setattr(gateway, "get_gateway_runtime_snapshot", lambda **_: snap)
    monkeypatch.setattr(gateway, "named_profile_served_by_running_multiplexer", lambda *a, **k: True)
    assert serve_cutover._gateway_state() == (None, True)
    monkeypatch.setattr(gateway, "named_profile_served_by_running_multiplexer", lambda *a, **k: False)
    monkeypatch.setattr(gateway, "_is_service_installed", lambda: False)  # never this machine's units
    assert serve_cutover._gateway_state() == (False, False)


def test_printed_commands_target_this_profile(host, monkeypatch, tmp_path):
    """Every step targets this profile, except `gateway install`: a named profile is refused a gateway of its
    own, so that step names the home whose gateway serves it."""
    from hermes_cli import gateway
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    root, work = _profile(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(work))
    host.backends, host.gateway = [_UNIT], (False, False)
    facts = serve_cutover.collect()
    prefix = hermes_command(str(work))
    assert facts.command == prefix and prefix != "hermes"
    step = serve_cutover.next_step(facts)
    for args in ("webapp", "gateway migrate --backends --apply --dry-run"):
        assert f"`{prefix} {args}`" in step
    assert f"`{hermes_command(str(root))} gateway install`" in step and f"`{prefix} gateway install`" not in step
    assert f"`{prefix} webapp`" in serve_cutover.status_line(facts)
    monkeypatch.setattr(gateway, "_current_profile_name", lambda: "work")
    assert gateway._named_profile_refused_under_multiplexer() is True  # what `-p work gateway install` does


def test_named_profile_without_a_service_reads_the_host_gateway(monkeypatch, tmp_path):
    from hermes_cli import gateway
    from hermes_constants import get_hermes_home
    root, work = _profile(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(work))
    installed, snapshots = {str(root): True, str(work): False}, []
    monkeypatch.setattr(gateway, "get_gateway_runtime_snapshot", lambda **_: snapshots.append(get_hermes_home()) or
                        SimpleNamespace(running=False, service_installed=installed[str(get_hermes_home())]))
    monkeypatch.setattr(gateway, "_is_service_installed", lambda: installed[str(get_hermes_home())])
    monkeypatch.setattr(gateway, "named_profile_served_by_running_multiplexer", lambda *a, **k: False)
    assert serve_cutover._gateway_state() == (True, False)  # the host's service, installed and stopped
    assert get_hermes_home() == work and snapshots == [work]  # no pid probe (stale-record cleanup) on the host
    (work / "config.yaml").write_text("gateway:\n  standalone: true\n")  # a standalone profile: its own
    assert serve_cutover._gateway_state() == (False, False)


def test_full_status_on_a_multiplexed_profile_has_the_web_row(host, monkeypatch, capsys):
    from hermes_cli import gateway
    host.mode = "legacy"
    snap = SimpleNamespace(running=False, manager="systemd (user)", gateway_pids=(),
                           has_process_service_mismatch=False, service_installed=False, service_running=False)
    monkeypatch.setattr(gateway, "get_gateway_runtime_snapshot", lambda **_: snap)
    monkeypatch.setattr(gateway, "named_profile_served_by_running_multiplexer", lambda *a, **k: True)
    status._render_gateway(SimpleNamespace(config={}))
    out = capsys.readouterr().out
    assert "default-profile multiplexer" in out and "Web:" in out and "legacy" in out


def test_status_row_starts_no_process_on_a_clean_host(host, monkeypatch, capsys):
    """Status skips the gateway snapshot (its row never uses it) and scans only when a unit file exists."""
    scanned = []
    monkeypatch.setattr(serve_cutover, "_unit_files_present", lambda: False)
    monkeypatch.setattr("hermes_cli.gateway_migrate_backends.collect_backends", lambda: scanned.append(1) or [])
    monkeypatch.setattr(serve_cutover, "_gateway_state", lambda: scanned.append("snapshot") or (True, True))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: scanned.append("run"))
    assert _status_row(capsys) == ""
    assert scanned == []
    serve_cutover.collect()  # doctor's thorough scan still runs both
    assert scanned == [1, "snapshot"]


def test_unit_file_hint_reads_the_usual_folders(monkeypatch, tmp_path):
    from hermes_cli import main_dashboard
    folder = tmp_path / "user"
    folder.mkdir()
    monkeypatch.setattr(serve_cutover, "_UNIT_DIRS", (str(folder), str(tmp_path / "missing")))
    monkeypatch.setattr(main_dashboard, "_launchd_plist_dirs", list)  # never this machine's plists
    assert serve_cutover._unit_files_present() is False
    (folder / "hermes-gateway.service").write_text("")
    assert serve_cutover._unit_files_present() is False
    (folder / "hermes-dashboard.service").write_text("")
    assert serve_cutover._unit_files_present() is True


def test_unit_file_hint_reads_what_a_plist_runs(monkeypatch, tmp_path):
    """A hand-written plist can have any name: the one ``collect_backends`` would report counts too."""
    import plistlib
    from hermes_cli import main_dashboard
    agents = tmp_path / "LaunchAgents"
    agents.mkdir()
    monkeypatch.setattr(serve_cutover, "_UNIT_DIRS", (str(agents),))
    monkeypatch.setattr(main_dashboard, "_launchd_plist_dirs", lambda: [("agent", agents)])

    def plist(label, *argv):
        (agents / f"{label}.plist").write_bytes(plistlib.dumps({"Label": label, "ProgramArguments": list(argv)}))
    plist("ai.hermes.gateway", "/usr/local/bin/hermes", "gateway", "run")
    assert serve_cutover._unit_files_present() is False
    plist("ai.hermes.dashboard", "/usr/local/bin/hermes", "dashboard", "--port", "9119")
    assert serve_cutover._unit_files_present() is True
