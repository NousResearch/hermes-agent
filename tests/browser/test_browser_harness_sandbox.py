"""``browser.harness_placement: sandbox`` (browser/harness_sandbox.py): browser_exec's Python runs inside the
terminal sandbox next to the sandbox's browser, and never on the host.

Covers: the config value, the routes that are refused before any browser exists, the in-sandbox exec contract
(stdin code, sandbox-loopback CDP endpoint, no host credentials, created-tab report, error codes), the real
wrapper script under bash, screenshot copy-out, browser_exec wiring (the host harness is never launched), and
the sandbox image pin matching Hermes's own.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.browser_use_cli as bu_cli
from browser import harness_sandbox as hs
from browser import session as bs
from browser import session_sandbox
from terminal_backends import streams

_REPO = Path(__file__).resolve().parents[2]
_SANDBOX_INFO = {
    "cdp_url": "ws://127.0.0.1:41234/devtools/browser/abc",          # host side of the forward
    "sandbox_cdp_url": "ws://127.0.0.1:9333/devtools/browser/abc",   # the same browser inside the sandbox
    "features": {"local": True, "sandbox": True},
}


class _Exec:
    """Records ``streams.run_in`` calls and answers with a scripted CompletedProcess."""

    def __init__(self, returncode=0, stdout=b"", stderr=b""):
        self.calls = []
        self.reply = (returncode, stdout, stderr)

    def __call__(self, env, argv, *, child_env=None, user=None, timeout=30.0, stdin=None):
        self.calls.append(SimpleNamespace(env=env, argv=list(argv), child_env=dict(child_env or {}), user=user,
                                          timeout=timeout, stdin=stdin))
        rc, out, err = self.reply
        return subprocess.CompletedProcess(argv, rc, out, err)


@pytest.fixture
def sandbox(monkeypatch):
    """A sandbox session and exec target; never a real container."""
    fake = _Exec()
    monkeypatch.setattr(bs, "get_session_info", lambda key: dict(_SANDBOX_INFO))
    monkeypatch.setattr(session_sandbox, "exec_target", lambda: ("sandbox-env", "pn"))
    monkeypatch.setattr(streams, "run_in", fake)
    return fake


# ── config ──────────────────────────────────────────────────────────────────────────────────────────────

def test_placement_defaults_to_host_and_rejects_unknown_values():
    assert hs.placement({}) == hs.HOST
    assert hs.placement({"harness_placement": " Sandbox "}) == hs.SANDBOX
    with pytest.raises(hs.SandboxHarnessError, match="harness_placement"):
        hs.placement({"harness_placement": "sandboxed"})


def test_default_config_ships_host_placement():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["browser"]["harness_placement"] == "host"


# ── routes refused before a browser exists ─────────────────────────────────────────────────────────────

@pytest.fixture
def routes(monkeypatch):
    from bots.desktop import placement as bd_placement
    from browser import session_cdp, session_cloud
    state = {"override": "", "provider": None, "where": bd_placement.Placement(bd_placement.TERMINAL, "docker")}
    monkeypatch.setattr(session_cdp, "get_cdp_override", lambda: state["override"])
    monkeypatch.setattr(session_cloud, "get_cloud_provider", lambda: state["provider"])
    monkeypatch.setattr(bd_placement, "resolve", lambda: state["where"])
    return state


def test_terminal_placement_is_allowed(routes):
    assert hs.route_refusal(False, cdp_env_set=False) is None


@pytest.mark.parametrize("change, needle", [
    ({"local": True}, "real browser profile"),
    ({"cdp_env_set": True}, "BU_CDP_"),
    ({"override": "ws://10.0.0.5:9222"}, "browser.cdp_url"),
    ({"provider": object()}, "cloud browser provider"),
])
def test_routes_that_leave_the_sandbox_are_refused(routes, change, needle):
    routes.update({k: v for k, v in change.items() if k in ("override", "provider")})
    refusal = hs.route_refusal(change.get("local", False), cdp_env_set=change.get("cdp_env_set", False))
    assert refusal and needle in refusal


def test_browser_outside_the_sandbox_is_refused(routes):
    from bots.desktop import placement as bd_placement
    routes["where"] = bd_placement.Placement(bd_placement.GATEWAY, "local")
    assert "inside the terminal sandbox" in hs.route_refusal(False, cdp_env_set=False)
    routes["where"] = bd_placement.Placement(bd_placement.REFUSED, "modal", "modal cannot host a screen yet")
    assert "modal cannot host a screen yet" in hs.route_refusal(False, cdp_env_set=False)


# ── the in-sandbox exec ────────────────────────────────────────────────────────────────────────────────

def test_run_execs_in_the_sandbox_against_its_loopback_endpoint(sandbox):
    sandbox.reply = (0, b"title: Example\n", b"warn\n" + hs._TARGETS_MARKER.encode() + b"\nT1\nT2\nT1\n")
    ran = hs.run("print(page_info())", cache_key="k", session="r7k2", task_id="task/1", timeout=40,
                 launcher_source="LAUNCHER")
    call, = sandbox.calls
    assert call.env == "sandbox-env" and call.user == "pn"
    assert call.stdin == b"print(page_info())"
    assert call.argv[:2] == ["bash", "-c"] and call.argv[3:] == ["hermes-browser-exec", "task_1", "40", "LAUNCHER"]
    # The sandbox-side endpoint, never the host forward; nothing from the host's environment.
    assert call.child_env == {"BU_CDP_WS": _SANDBOX_INFO["sandbox_cdp_url"], "ANONYMIZED_TELEMETRY": "false",
                              "BH_UPDATE_CHECK": "0", "BU_NAME": "r7k2"}
    assert call.timeout > 40
    assert ran["stdout"] == "title: Example\n" and ran["stderr"] == "warn"
    assert ran["created_targets"] == ["T1", "T2"] and ran["cdp_url"] == _SANDBOX_INFO["cdp_url"]
    assert ran["returncode"] == 0 and ran["workspace"].endswith("/task_1")


def test_run_refuses_a_non_sandbox_session(sandbox, monkeypatch):
    monkeypatch.setattr(bs, "get_session_info", lambda key: {"cdp_url": "ws://127.0.0.1:1/x", "features": {"local": True}})
    with pytest.raises(hs.SandboxHarnessError, match="not a sandbox session"):
        hs.run("1", cache_key="k", session="", task_id=None, timeout=10, launcher_source="L")
    assert sandbox.calls == []


@pytest.mark.parametrize("rc, exc, needle", [
    (hs._HARNESS_MISSING_RC, hs.SandboxHarnessError, "not installed in the terminal sandbox"),
    (hs._WORKSPACE_RC, hs.SandboxHarnessError, "workspace"),
    (124, TimeoutError, "timed out"),
])
def test_run_maps_wrapper_exit_codes(sandbox, rc, exc, needle):
    sandbox.reply = (rc, b"", b"")
    with pytest.raises(exc, match=needle):
        hs.run("1", cache_key="k", session="", task_id=None, timeout=10, launcher_source="L")


def test_harness_errors_are_reported_not_raised(sandbox):
    sandbox.reply = (1, b"", b"Traceback ...\nNameError: x\n" + hs._TARGETS_MARKER.encode() + b"\n")
    ran = hs.run("x", cache_key="k", session="", task_id=None, timeout=10, launcher_source="L")
    assert ran["returncode"] == 1 and "NameError" in ran["stderr"] and ran["created_targets"] == []


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("timeout"), reason="POSIX shell wrapper")
def test_wrapper_script_contract_under_bash(tmp_path):
    """The real wrapper: workspace under $HOME, harness probe, launcher run with stdin, tab log reported."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "python3"
    fake.write_text(
        "#!/bin/sh\n"
        'case "$2" in "import browser_harness.run") exit ${PROBE_RC:-0};; esac\n'
        'echo "ws=$BH_AGENT_WORKSPACE cdp=$BU_CDP_WS"; cat; echo; echo TAB9 >> "$HERMES_BROWSER_CREATED_TARGETS_FILE"\n'
        "exit 5\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    env = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path / "home"), "BU_CDP_WS": "ws://in"}
    argv = ["bash", "-c", hs._WRAPPER, "hermes-browser-exec", "t1", "20", "LAUNCHER"]
    proc = subprocess.run(argv, input=b"print(1)", capture_output=True, env=env, timeout=30, check=False)
    assert proc.returncode == 5
    out = proc.stdout.decode()
    assert f"ws={tmp_path}/home/.hermes/browser-use/workspace/t1 cdp=ws://in" in out and "print(1)" in out
    _, _, targets = proc.stderr.decode().partition(hs._TARGETS_MARKER)
    assert targets.split() == ["TAB9"]
    assert not list((tmp_path / "home/.hermes/browser-use/workspace/t1").glob(".created-targets-*"))
    missing = subprocess.run(argv, input=b"", capture_output=True, env={**env, "PROBE_RC": "1"}, timeout=30, check=False)
    assert missing.returncode == hs._HARNESS_MISSING_RC


def test_screenshot_is_copied_out_by_bytes(sandbox, tmp_path):
    png = b"\x89PNG\r\n\x1a\nfake"
    sandbox.reply = (0, base64.b64encode(png), b"")
    out = hs.copy_screenshot("/home/pn/.config/browser-harness/tmp/shot.png", 12.0, tmp_path / "shots")
    assert out and Path(out).read_bytes() == png and Path(out).parent == tmp_path / "shots"
    call, = sandbox.calls
    assert call.argv[3:] == ["hermes-shot", "/home/pn/.config/browser-harness/tmp/shot.png", "14",
                             str(hs._SHOT_MAX_BYTES)]


def test_screenshot_copy_skips_stale_and_non_images(sandbox, tmp_path):
    sandbox.reply = (3, b"", b"")
    assert hs.copy_screenshot("/tmp/old.png", 5.0, tmp_path) is None
    assert hs.copy_screenshot("/etc/passwd", 5.0, tmp_path) is None
    assert len(sandbox.calls) == 1  # the non-image path never reaches the sandbox


# ── browser_exec wiring ────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def no_host_harness(monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("the host harness must never launch under harness_placement: sandbox")
    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", boom)
    monkeypatch.setattr(bu_cli, "_read_browser_cfg", lambda: {"harness_placement": "sandbox"})


def test_browser_exec_runs_in_sandbox_and_never_on_host(no_host_harness, monkeypatch, tmp_path):
    seen = {}

    def fake_run(code, **kw):
        seen.update(kw, code=code)
        return {"stdout": "hi /home/pn/shot.png\n", "stderr": "", "returncode": 0, "workspace": "~/ws",
                "created_targets": ["T1"], "cdp_url": "ws://host-forward"}

    recorded = []
    monkeypatch.setattr(hs, "route_refusal", lambda local, cdp_env_set: None)
    monkeypatch.setattr(hs, "run", fake_run)
    monkeypatch.setattr(hs, "copy_screenshot", lambda path, age, dest: None)
    monkeypatch.setattr(bu_cli, "record_session_created_targets",
                        lambda key, targets, cdp_url: recorded.append((key, targets, cdp_url)))
    out = json.loads(bu_cli.browser_exec("print('hi')", session="r7k2", task_id="t"))
    assert out["success"] and out["harness"] == "sandbox" and out["session"] == "r7k2" and "hi" in out["output"]
    assert seen["code"].endswith("print('hi')") and seen["session"] == "r7k2"
    assert "shot.install(" in seen["launcher_source"]
    assert recorded == [(bu_cli._backend_cache_key("t", "r7k2"), ["T1"], "ws://host-forward")]


def test_browser_exec_refusal_never_falls_back_to_host(no_host_harness, monkeypatch):
    monkeypatch.setattr(hs, "route_refusal", lambda local, cdp_env_set: "browser is on the gateway")
    out = json.loads(bu_cli.browser_exec("print(1)"))
    assert "browser is on the gateway" in out["error"]


def test_browser_exec_refuses_when_the_policy_lookup_fails(no_host_harness, monkeypatch):
    def broken(local, cdp_env_set):
        raise OSError("config unreadable")
    monkeypatch.setattr(hs, "route_refusal", broken)
    out = json.loads(bu_cli.browser_exec("print(1)"))
    assert "could not confirm" in out["error"]


def test_browser_exec_rejects_an_unknown_placement(no_host_harness, monkeypatch):
    monkeypatch.setattr(bu_cli, "_read_browser_cfg", lambda: {"harness_placement": "container"})
    assert "harness_placement" in json.loads(bu_cli.browser_exec("print(1)"))["error"]


def test_inline_launcher_carries_the_helpers_source():
    from tools import browser_use_shot
    src = browser_use_shot.inline_launcher(browser_use_shot.ACTIVATE_NEVER)
    compile(src, "<launcher>", "exec")
    assert "def install(" in src and "/tools/browser_use_shot.py" not in src.split("exec(compile(")[0]


# ── the sandbox image ──────────────────────────────────────────────────────────────────────────────────

def test_sandbox_image_pins_the_same_browser_harness_as_hermes():
    pyproject = (_REPO / "pyproject.toml").read_text(encoding="utf-8")
    dockerfile = (_REPO / "docker" / "sandbox-desktop.Dockerfile").read_text(encoding="utf-8")
    hermes_pin = re.search(r'"browser-harness==([0-9][^;"\s]*)', pyproject).group(1)
    image_pin = re.search(r"ARG BROWSER_HARNESS_VERSION=(\S+)", dockerfile).group(1)
    assert image_pin == hermes_pin
