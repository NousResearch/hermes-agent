"""``hermes egress log``: sandbox requests read from iron-proxy v0.50 per-request records.

The fixture lines are the exact shape the pinned v0.50.0 daemon writes to ``iron-proxy.log``
(captured from a live run): a ``msg: "request"`` line with an ``audit`` group, plus transform
traces Hermes must never surface.
"""

from __future__ import annotations

import argparse
import json
import subprocess

import pytest

from hermes_cli import proxy_cli
from hermes_constants import get_hermes_home
from terminal_backends import docker as docker_env
from terminal_backends import docker_egress
from tools import terminal_tool

_SECRET_PATH_TOKEN = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"


def _line(ts: str, remote: str, method: str, host: str, path: str, status: int, action: str = "allow") -> str:
    return json.dumps({
        "time": ts, "level": "INFO", "msg": "request",
        "audit": {"host": host, "method": method, "path": path, "remote_addr": remote, "sni": host,
                  "mode": "mitm", "action": action, "status_code": status, "duration_ms": 257.4},
        "request_transforms": [{"name": "secrets", "action": "allow", "duration_ms": 0.004,
                                "annotations": {"swapped": [{"secret": "OPENAI_API_KEY",
                                                             "locations": ["header:Authorization"]}]}}],
    })


def _write_egress_state(*, enabled: bool) -> None:
    home = get_hermes_home()
    (home / "config.yaml").write_text(f"proxy:\n  enabled: {str(enabled).lower()}\n", encoding="utf-8")
    proxy = home / "proxy"
    proxy.mkdir(parents=True, exist_ok=True)
    # What the Docker backend appends when it starts an egress-routed sandbox.
    (proxy / "sandboxes.jsonl").write_text("".join(
        json.dumps({"ts": 1.0, "ip": ip, "task_id": task, "container": cid}) + "\n"
        for ip, task, cid in (("172.17.0.4", "profile:work:sess_A", "edddc2d5da6f"),
                              ("172.17.0.5", "sess_B", "0ce974ee2506"))
    ), encoding="utf-8")
    later = "2999-01-01T00:00:0{}.000000000-08:00"
    (proxy / "iron-proxy.log").write_text("\n".join([
        json.dumps({"time": later.format(0), "level": "INFO", "msg": "iron-proxy started"}),
        _line(later.format(1), "172.17.0.4:5001", "CONNECT", "httpbin.org:443", "", 200),
        _line(later.format(2), "172.17.0.4:5001", "GET", "httpbin.org",
              f"/key/{_SECRET_PATH_TOKEN}/x?api_key=QSECRET", 200),
        _line(later.format(3), "172.17.0.4:5002", "CONNECT", "evil.example.org:443", "", 403, action="reject"),
        _line(later.format(4), "172.17.0.5:6001", "GET", "httpbin.org", "/status/418", 418),
    ]) + "\n", encoding="utf-8")


def _egress_log(capsys, monkeypatch, *argv: str) -> list[list[str]]:
    """Output rows of the real ``hermes egress log`` command, split into words."""
    monkeypatch.setenv("COLUMNS", "200")
    parser = argparse.ArgumentParser()
    proxy_cli.register_cli(parser)
    args = parser.parse_args(["log", *argv])
    assert args.func(args) == 0
    return [line.split() for line in capsys.readouterr().out.splitlines()]


def test_session_log_lists_only_that_sandboxs_requests_without_secrets(capsys, monkeypatch):
    _write_egress_state(enabled=True)

    _, denied, allowed = _egress_log(capsys, monkeypatch, "--session", "sess_A")

    # Newest first; the allowed CONNECT is folded into the request it tunnelled, the denied one stays.
    assert denied[1:] == ["CONNECT", "evil.example.org:443", "403", "257"]
    assert allowed[1:3] == ["GET", "httpbin.org"] and allowed[-2:] == ["200", "257"]
    assert allowed[3].startswith("/key/") and allowed[3].endswith("/x")
    for leaked in (_SECRET_PATH_TOKEN, "QSECRET", "api_key"):
        assert leaked not in " ".join(allowed)


def test_printed_fields_never_carry_a_secret(capsys, monkeypatch):
    """A webhook path is the credential, and only its host says so. Host and method are free text the
    sandbox chooses, and a refused request still prints them."""
    _write_egress_state(enabled=True)
    slack, discord, teams = "Zq8" * 8, "Yw7-" * 17, "Xv6" * 12
    requests = [
        ("POST", "hooks.slack.com", f"/services/T0AAAAAAA/B0BBBBBBB/{slack}"),
        ("POST", "hooks.slack.com:443", f"/triggers/T0AAAAAAA/1234567/{slack}"),
        ("POST", "discord.com", f"/api/v10/webhooks/123456789012345678/{discord}"),
        ("POST", "acme.webhook.office.com", f"/webhookb2/{teams}"),
        ("GET", "", f"/key/{_SECRET_PATH_TOKEN}"),
        ("GET", "httpbin.org", "/get?token=QSECRET"),
        ("CONNECT", f"{_SECRET_PATH_TOKEN}.evil.example:443", ""),
        (_SECRET_PATH_TOKEN, "httpbin.org", "/plain/path"),
    ]
    (get_hermes_home() / "proxy" / "iron-proxy.log").write_text("".join(
        _line(f"2999-01-01T00:00:0{n}.000000000-08:00", "172.17.0.4:5001", *r, 403, action="reject") + "\n"
        for n, r in enumerate(requests)), encoding="utf-8")

    printed = [" ".join(row) for row in _egress_log(capsys, monkeypatch)]

    assert len(printed) == 1 + len(requests)
    for secret in (slack, discord, teams, _SECRET_PATH_TOKEN, "QSECRET"):
        assert not [row for row in printed if secret in row]
    assert "hooks.slack.com /services/T0AAAAAAA/B0BBBBBBB/" in printed[-1]
    assert "httpbin.org /plain/path 403" in printed[1]


def test_egress_off_exposes_no_request_log(capsys, monkeypatch):
    _write_egress_state(enabled=False)

    out = _egress_log(capsys, monkeypatch, "--session", "sess_A")

    assert out[0][:3] == ["Egress", "is", "disabled"]
    assert "httpbin.org" not in str(out)


def test_profile_shared_sandbox_rows_show_in_every_session(capsys, monkeypatch):
    """Persistent Docker (the default) shares one container per profile, keyed ``default`` or
    ``profile:<name>``: its rows belong to each session of the profile. A session-keyed
    container's, or an image-override rollout's, rows stay with that task."""
    _write_egress_state(enabled=True)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    ip = {}
    monkeypatch.setattr(docker_egress, "run_capture", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, stdout=ip["next"] + " ", stderr=""))
    terminal_tool.register_task_env_overrides("rollout_1", {"docker_image": "bench:1"})
    try:
        for persistent, task, addr in (("true", "profile:work", "172.17.0.9"), ("false", "sess_C", "172.17.0.10"),
                                       ("false", "default", "172.17.0.11"), ("true", "rollout_1", "172.17.0.12")):
            monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", persistent)
            ip["next"] = addr
            docker_egress.register_egress_sandbox("docker", "abcdef123456", task, "on")
    finally:
        terminal_tool.clear_task_env_overrides("rollout_1")
    with (get_hermes_home() / "proxy" / "iron-proxy.log").open("a", encoding="utf-8") as f:
        for n, addr in enumerate(("172.17.0.9", "172.17.0.10", "172.17.0.11", "172.17.0.12")):
            f.write(_line(f"2999-01-01T00:00:1{n}.000000000-08:00", f"{addr}:7001", "GET", "httpbin.org",
                          f"/from/{addr}", 200) + "\n")

    def paths(session):
        return [row[3] for row in _egress_log(capsys, monkeypatch, "--session", session)[1:]]

    assert paths("20261117_any") == ["/from/172.17.0.11", "/from/172.17.0.9"]
    assert paths("sess_C") == ["/from/172.17.0.11", "/from/172.17.0.10", "/from/172.17.0.9"]
    assert paths("rollout_1") == ["/from/172.17.0.12", "/from/172.17.0.11", "/from/172.17.0.9"]


@pytest.mark.platforms("posix")
def test_recovery_registers_the_new_container_before_its_startup_requests(monkeypatch):
    """A login script may call out while recovery initialises the shell; a request older than the
    registration would belong to nobody. The registry is private even when restored group-readable."""
    _write_egress_state(enabled=True)
    registry = get_hermes_home() / "proxy" / "sandboxes.jsonl"
    registry.chmod(0o644)
    env = docker_env.DockerEnvironment.__new__(docker_env.DockerEnvironment)
    env._container_id, env._image, env._docker_exe, env._task_id = "old", "", "docker", "default"
    env._labels = {"hermes-egress": "on"}
    monkeypatch.setattr(docker_env.DockerEnvironment, "_find_reusable_container",
                        lambda self, *a: ("newcid", "running"))
    monkeypatch.setattr(docker_egress, "run_capture", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, stdout="172.17.0.20 ", stderr=""))
    at_init = []
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session",
                        lambda self: at_init.append(registry.read_text(encoding="utf-8").splitlines()[-1]))

    assert env._recreate_container() is True
    assert json.loads(at_init[0])["ip"] == "172.17.0.20"
    assert registry.stat().st_mode & 0o777 == 0o600
