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
    assert "legacy" not in out and "hermes webapp" not in out and "⚠" not in out
    assert not finding.issues and not finding.manual_issues
    assert json.loads(json.dumps(serve_cutover.collect().to_dict())) == {
        "verdict": "cloud", "sessions_mode": None, "webapp_enabled": None, "gateway_installed": None,
        "gateway_running": None, "backends": []}
    assert _status_row(capsys) == ""


def test_legacy_gets_a_hint(host, capsys):
    host.mode = "legacy"
    out, finding = _doctor(capsys)
    assert "⚠" in out and "dashboard.sessions: legacy" in out
    assert "Mobile and Desktop" in out and "hermes webapp" in out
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
                                             ((False, False), "hermes gateway install")])
def test_standalone_service_is_named(host, capsys, gateway, words):
    desktop = BackendItem(supervisor="desktop-local", running=True, pid=7, this_home=True)
    other_home = BackendItem(supervisor="systemd", running=True, pid=8, unit="hermes-serve@x.service",
                             this_home=False)
    host.backends, host.gateway = [_UNIT, desktop, other_home], gateway
    out, finding = _doctor(capsys)
    assert "systemd hermes-dashboard.service (running)" in out
    assert "desktop-local" not in out and "hermes-serve@x" not in out
    assert words in out and "hermes webapp" in out and "--apply --dry-run" in out
    assert "⚠" not in out and not finding.issues and not finding.manual_issues
    data = json.loads(json.dumps(serve_cutover.collect().to_dict()))
    assert data["verdict"] == "standalone" and [b["unit"] for b in data["backends"]] == ["hermes-dashboard.service"]
    assert "(next: `hermes webapp`)" in _status_row(capsys)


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
