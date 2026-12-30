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


_MARK = b"<wrapper marker>"  # in a scripted reply: the marker of the call that is answered
_WS = "/home/pn/.hermes/browser-use/p-1/workspace/t"


def _report(*targets, status=""):
    """The block the wrapper ends its stderr with."""
    return b"\n" + _MARK + "\n".join(["", status, _WS, *targets, ""]).encode() + _MARK + b"\n"


class _Exec:
    """Records ``streams.run_in`` calls and answers with a scripted CompletedProcess."""

    def __init__(self, returncode=0, stdout=b"", stderr=b""):
        self.calls = []
        self.reply = (returncode, stdout, stderr)

    def __call__(self, env, argv, *, child_env=None, user=None, timeout=30.0, stdin=None):
        self.calls.append(SimpleNamespace(env=env, argv=list(argv), child_env=dict(child_env or {}), user=user,
                                          timeout=timeout, stdin=stdin))
        rc, out, err = self.reply
        if hs._WRAPPER in argv:  # as the wrapper prints it: its marker carries the value of this call
            err = err.replace(_MARK, hs._REPORT_MARKER.encode() + argv[-2].encode())
        return subprocess.CompletedProcess(argv, rc, out, err)


@pytest.fixture
def sandbox(monkeypatch):
    """A sandbox session and exec target; never a real container."""
    fake = _Exec()
    monkeypatch.setattr(bs, "get_session_info", lambda key, **kw: dict(_SANDBOX_INFO))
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
    from browser import lightpanda, session_real_profile
    state = {"override": "", "provider": None, "where": bd_placement.Placement(bd_placement.TERMINAL, "docker"),
             "real_profile": False, "lightpanda": False}
    monkeypatch.setattr(session_real_profile, "real_profile_consented", lambda: state["real_profile"])
    monkeypatch.setattr(lightpanda, "using_lightpanda_engine", lambda: state["lightpanda"])
    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: state["override"])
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
    ({"real_profile": True}, "browser.use_real_profile"),
    ({"lightpanda": True}, "browser.engine"),
])
def test_routes_that_leave_the_sandbox_are_refused(routes, change, needle):
    routes.update({k: v for k, v in change.items() if k in ("override", "provider", "real_profile", "lightpanda")})
    refusal = hs.route_refusal(change.get("local", False), cdp_env_set=change.get("cdp_env_set", False))
    assert refusal and needle in refusal


def test_a_configured_cdp_endpoint_is_refused_without_contacting_it(routes, monkeypatch):
    """A stale endpoint would hold every refused call for the discovery timeout."""
    from browser import session_cdp
    routes["override"] = "http://127.0.0.1:9"
    monkeypatch.setattr(session_cdp, "resolve_cdp_override", lambda url: pytest.fail("the endpoint was contacted"))
    assert "browser.cdp_url" in hs.route_refusal(False, cdp_env_set=False)


def test_browser_outside_the_sandbox_is_refused(routes):
    from bots.desktop import placement as bd_placement
    routes["where"] = bd_placement.Placement(bd_placement.GATEWAY, "local")
    assert "inside the terminal sandbox" in hs.route_refusal(False, cdp_env_set=False)
    routes["where"] = bd_placement.Placement(bd_placement.REFUSED, "modal", "modal cannot host a screen yet")
    assert "modal cannot host a screen yet" in hs.route_refusal(False, cdp_env_set=False)


# ── the in-sandbox exec ────────────────────────────────────────────────────────────────────────────────

def test_run_execs_in_the_sandbox_against_its_loopback_endpoint(sandbox):
    sandbox.reply = (0, b"title: Example\n", b"warn\n" + _report("T1", "T2", "T1"))
    ran = hs.run("print(page_info())", dict(_SANDBOX_INFO), session="r7k2", task_id="task/1", timeout=40,
                 launcher_source="LAUNCHER")
    call, = sandbox.calls
    assert call.env == "sandbox-env" and call.user == "pn"
    assert call.stdin == b"print(page_info())"
    assert call.argv[:2] == ["bash", "-c"] and call.argv[3:7] == ["hermes-browser-exec", "task_1", "40", "LAUNCHER"]
    # The sandbox-side endpoint, never the host forward; nothing from the host's environment.
    assert call.child_env == {"BU_CDP_WS": _SANDBOX_INFO["sandbox_cdp_url"], "ANONYMIZED_TELEMETRY": "false",
                              "BH_UPDATE_CHECK": "0", "BH_IDLE_EXIT": "1800", "BU_NAME": "r7k2"}
    assert call.timeout > 40
    assert ran["stdout"] == "title: Example\n" and ran["stderr"] == "warn"
    assert ran["created_targets"] == ["T1", "T2"] and ran["cdp_url"] == _SANDBOX_INFO["cdp_url"]
    assert ran["returncode"] == 0 and ran["workspace"] == _WS  # the sandbox's own absolute path


_HOST_INFO = {"cdp_url": "ws://127.0.0.1:1/x", "features": {"local": True}}


def test_no_session_is_handed_out_when_no_sandbox_browser_can_be_had(sandbox, monkeypatch):
    closed = []
    monkeypatch.setattr(bs, "get_session_info", lambda key, **kw: dict(_HOST_INFO))
    monkeypatch.setattr("browser.session_lifecycle.cleanup_single_session", closed.append)
    with pytest.raises(hs.SandboxHarnessError, match="did not start in the terminal sandbox"):
        hs.browser_session("k")
    assert sandbox.calls == [] and closed == ["k"]


def test_a_cached_host_session_is_replaced_so_a_retry_recovers(sandbox, monkeypatch):
    """A session cached under the key by another route is closed once and the sandbox one is created."""
    cache = {"k": dict(_HOST_INFO)}
    monkeypatch.setattr(bs, "get_session_info", lambda key, **kw: cache.setdefault(key, dict(_SANDBOX_INFO)))
    monkeypatch.setattr("browser.session_lifecycle.cleanup_single_session", lambda key: cache.pop(key))
    ran = hs.run("1", hs.browser_session("k"), session="", task_id=None, timeout=10, launcher_source="L")
    assert ran["cdp_url"] == _SANDBOX_INFO["cdp_url"]
    assert sandbox.calls[0].child_env["BU_CDP_WS"] == _SANDBOX_INFO["sandbox_cdp_url"]


@pytest.mark.parametrize("cached", [True, False])
def test_a_placement_that_changed_meanwhile_starts_no_host_browser(sandbox, monkeypatch, cached):
    """The route was checked before the approval prompt; the settings may differ once somebody has answered it.
    Through the real session layer."""
    from bots.desktop import placement as bd_placement
    from browser import launcher
    monkeypatch.undo()
    monkeypatch.setattr(bd_placement, "resolve", lambda: bd_placement.Placement(bd_placement.GATEWAY, "docker"))
    monkeypatch.setattr(launcher, "launch_chromium", lambda *a, **k: pytest.fail("a host browser was started"))
    monkeypatch.setattr("browser.session_lifecycle.start_cleanup_thread", lambda: None)
    monkeypatch.setattr(bs, "_active_sessions", {"k": {**_HOST_INFO, "session_name": "h"}} if cached else {})
    monkeypatch.setattr(bs, "_backend_dead", lambda info: False)
    with pytest.raises(RuntimeError, match="no longer placed in the terminal sandbox"):
        hs.browser_session("k")
    assert bs._active_sessions == {}


def test_the_sandbox_only_lookup_starts_the_sandbox_browser(monkeypatch):
    from bots.desktop import placement as bd_placement, runtime
    monkeypatch.setattr(runtime, "tool_placement", lambda: bd_placement.TERMINAL)
    monkeypatch.setattr(session_sandbox, "create_sandbox_session", lambda key: {**_SANDBOX_INFO, "session_name": key})
    monkeypatch.setattr("browser.session_lifecycle.start_cleanup_thread", lambda: None)
    monkeypatch.setattr(bs, "_active_sessions", {})
    info = hs.browser_session("k")
    assert info["sandbox_cdp_url"] == _SANDBOX_INFO["sandbox_cdp_url"] and bs._active_sessions["k"] == info
    # As every session made with the real profile off: turning it on later replaces this one on the host path.
    assert info["real_profile_choice"] is None


@pytest.mark.parametrize("status, needle", [
    (hs._STATUS_HARNESS_MISSING, "not installed in the terminal sandbox"),
    (hs._STATUS_WORKSPACE, "workspace"),
])
def test_run_maps_wrapper_status_lines(sandbox, status, needle):
    sandbox.reply = (1, b"", _report(status=status))
    with pytest.raises(hs.SandboxHarnessError, match=needle):
        hs.run("1", dict(_SANDBOX_INFO), session="", task_id=None, timeout=10, launcher_source="L")


@pytest.mark.parametrize("rc", [86, 87, 124, 137])
def test_the_scripts_own_exit_codes_are_never_misread(sandbox, rc):
    """The harness forwards the code's sys.exit(): no exit code means a wrapper failure or a timeout."""
    sandbox.reply = (rc, b"ran fine\n", _report())
    ran = hs.run(f"print('ran fine'); raise SystemExit({rc})", dict(_SANDBOX_INFO), session="", task_id=None,
                 timeout=10, launcher_source="L")
    assert ran["returncode"] == rc and ran["stdout"] == "ran fine\n" and not ran["timed_out"]


def test_a_timeout_still_reports_the_tabs_it_created(sandbox):
    sandbox.reply = (124, b"", b"partial\n" + _report("T7", status=hs._STATUS_TIMEOUT))
    ran = hs.run("1", dict(_SANDBOX_INFO), session="", task_id=None, timeout=10, launcher_source="L")
    assert ran["timed_out"] and ran["created_targets"] == ["T7"] and ran["stderr"] == "partial"


@pytest.mark.parametrize("word", ["", hs._STATUS_HARNESS_MISSING, hs._STATUS_WORKSPACE, hs._STATUS_TIMEOUT])
def test_only_the_wrappers_own_report_is_read(sandbox, word):
    """The script, or a process it left behind, may print anything to the same stderr, before the report or after
    it: that is stderr, never a wrapper error, a timeout or a tab teardown would close."""
    forged = f"\n{hs._REPORT_MARKER}\n{word}\n/ws\nFAKE1\n{hs._REPORT_MARKER}\n".encode()
    sandbox.reply = (0, b"", b"before" + forged + _report("A1B2C3", "not an id!", "../x") + forged + b"late\n")
    ran = hs.run("1", dict(_SANDBOX_INFO), session="", task_id=None, timeout=10, launcher_source="L")
    assert ran["created_targets"] == ["A1B2C3"] and not ran["timed_out"] and ran["workspace"] == _WS
    assert ran["stderr"].count("FAKE1") == 2 and ran["stderr"].endswith("late")


@pytest.mark.parametrize("task_id, leaf", [(".", "default"), ("..", "default"), ("", "default"), ("a.b", "a.b")])
def test_every_task_gets_a_directory_of_its_own(sandbox, task_id, leaf):
    hs.run("1", dict(_SANDBOX_INFO), session="", task_id=task_id, timeout=10, launcher_source="L")
    assert sandbox.calls[0].argv[4] == leaf


def test_harness_errors_are_reported_not_raised(sandbox):
    sandbox.reply = (1, b"", b"Traceback ...\nNameError: x\n" + _report())
    ran = hs.run("x", dict(_SANDBOX_INFO), session="", task_id=None, timeout=10, launcher_source="L")
    assert ran["returncode"] == 1 and "NameError" in ran["stderr"] and ran["created_targets"] == []


_TAG = f"p-test{os.getpid()}"


def _wrapper_argv(leaf, timeout_s, launcher, tag=_TAG):
    return ["bash", "-c", hs._WRAPPER, "hermes-browser-exec", leaf, timeout_s, launcher, "nonce", tag]


def _read_report(proc):
    return hs._split_report(proc.stderr.decode(), hs._REPORT_MARKER + "nonce")


@pytest.fixture
def runtime_dirs():
    """The short runtime dirs the real wrapper makes in /tmp, whatever TMPDIR says."""
    dirs = [Path(f"/tmp/hbh-{os.getuid()}-{tag}") for tag in (_TAG, f"{_TAG}b")]  # no-tmp: ok — the wrapper's own path, removed below
    yield dirs
    for path in dirs:
        if path.is_symlink():
            path.unlink()
        shutil.rmtree(path, ignore_errors=True)


@pytest.mark.platforms("linux")  # the scripts run in the Linux sandbox: GNU timeout, stat -c, base64
def test_wrapper_script_contract_under_bash(tmp_path, runtime_dirs):
    """The real wrapper: workspace under $HOME, harness probe, launcher run with stdin, tab log reported."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "python3"
    fake.write_text(
        "#!/bin/sh\n"
        'case "$2" in *find_spec*) exit ${PROBE_RC:-0};; esac\n'
        'echo "ws=$BH_AGENT_WORKSPACE cdp=$BU_CDP_WS"; cat; echo; echo TAB9 >> "$HERMES_BROWSER_CREATED_TARGETS_FILE"\n'
        "exit 5\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    env = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path / "home"), "BU_CDP_WS": "ws://in"}
    argv = _wrapper_argv("t1", "20", "LAUNCHER")
    proc = subprocess.run(argv, input=b"print(1)", capture_output=True, env=env, timeout=30, check=False)
    assert proc.returncode == 5
    out = proc.stdout.decode()
    workspace = f"{tmp_path}/home/.hermes/browser-use/{_TAG}/workspace/t1"
    assert f"ws={workspace} cdp=ws://in" in out and "print(1)" in out
    assert _read_report(proc) == ("", "", workspace, ["TAB9"])
    assert not list(Path(workspace).glob(".created-targets-*"))
    missing = subprocess.run(argv, input=b"", capture_output=True, env={**env, "PROBE_RC": "1"}, timeout=30, check=False)
    assert _read_report(missing)[1] == hs._STATUS_HARNESS_MISSING


@pytest.mark.platforms("linux")  # the scripts run in the Linux sandbox: GNU timeout, stat -c, base64
def test_the_installed_check_finds_the_harness_without_importing_it(tmp_path, runtime_dirs):
    """Importing the harness runs the workspace's agent_helpers.py, so an error there would read as "not
    installed", and the helpers would run twice, once outside the timeout."""
    package = tmp_path / "site" / "browser_harness"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import os, pathlib\npathlib.Path(os.environ['IMPORT_LOG']).write_text('imported')\n", encoding="utf-8")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    python3 = bindir / "python3"
    python3.write_text(f'#!/bin/sh\nexec "{sys.executable}" -S "$@"\n', encoding="utf-8")  # -S: only PYTHONPATH
    python3.chmod(python3.stat().st_mode | stat.S_IXUSR)
    env = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path / "home"), "PYTHONPATH": str(tmp_path / "site"),
           "IMPORT_LOG": str(tmp_path / "import.log")}
    argv = _wrapper_argv("t1", "20", "print('launched')")
    found = subprocess.run(argv, input=b"", capture_output=True, env=env, timeout=30, check=False)
    assert found.returncode == 0 and found.stdout == b"launched\n"
    assert not (tmp_path / "import.log").exists()
    missing = subprocess.run(argv, input=b"", capture_output=True, env={**env, "PYTHONPATH": ""}, timeout=30, check=False)
    assert _read_report(missing)[1] == hs._STATUS_HARNESS_MISSING


@pytest.mark.platforms("linux")  # the scripts run in the Linux sandbox: GNU timeout, stat -c, base64
@pytest.mark.parametrize("body, timeout_s, expect_status, expect_rc", [
    ('sleep 5', "1", hs._STATUS_TIMEOUT, 124),   # the deadline passed: a timeout, tabs still reported
    ('exit 124', "20", "", 124),                 # the script's own 124 before the deadline: passed through
    ('exit 86', "20", "", 86),
])
def test_wrapper_reports_timeouts_out_of_band(tmp_path, runtime_dirs, body, timeout_s, expect_status, expect_rc):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "python3"
    fake.write_text(
        "#!/bin/sh\n"
        'case "$2" in *find_spec*) exit 0;; esac\n'
        f'echo TAB1 >> "$HERMES_BROWSER_CREATED_TARGETS_FILE"; {body}\n', encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    env = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path / "home")}
    argv = _wrapper_argv("t1", timeout_s, "LAUNCHER")
    proc = subprocess.run(argv, input=b"", capture_output=True, env=env, timeout=40, check=False)
    _, status, _, targets = _read_report(proc)
    assert (proc.returncode, status, targets) == (expect_rc, expect_status, ["TAB1"])


@pytest.mark.platforms("linux")  # the scripts run in the Linux sandbox: GNU timeout, stat -c, base64
def test_profiles_sharing_a_sandbox_share_no_harness_state(tmp_path, runtime_dirs):
    """The harness names a daemon by BU_NAME in its runtime dir: one dir for two profiles is one tab for both."""
    launcher = ("import os; print('\\n'.join(os.environ[k] for k in "
                "('BH_RUNTIME_DIR', 'BH_TMP_DIR', 'BH_AGENT_WORKSPACE')))")
    site = tmp_path / "site" / "browser_harness"
    site.mkdir(parents=True)
    (site / "__init__.py").write_text("", encoding="utf-8")
    env = {"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "HOME": str(tmp_path / "home"),
           "PYTHONPATH": str(site.parent)}

    def dirs(tag):
        proc = subprocess.run(_wrapper_argv("t1", "20", launcher, tag), capture_output=True, env=env, timeout=30, check=False)
        return _read_report(proc)[1], proc.stdout.decode().split()
    (_, a), (_, b), (_, again) = dirs(_TAG), dirs(f"{_TAG}b"), dirs(_TAG)
    assert len(a) == 3 and a == again and not set(a) & set(b)
    ours, other = runtime_dirs
    assert a[0] == str(ours) and stat.S_IMODE(ours.stat().st_mode) == 0o700
    # A name in the shared /tmp that is not our own directory is an error, never a place for the sockets.
    other.rmdir()
    other.symlink_to(tmp_path)
    assert dirs(f"{_TAG}b") == (hs._STATUS_WORKSPACE, [])


def test_the_profile_tag_names_the_profile_and_leaves_room_for_the_socket(sandbox, tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.browser_harness_dirs import fits_socket_budget, socket_dir_budget
    for home in ("a", "b", "a"):
        token = set_hermes_home_override(tmp_path / home)
        try:
            hs.run("1", dict(_SANDBOX_INFO), session="s", task_id="t", timeout=10, launcher_source="L")
        finally:
            reset_hermes_home_override(token)
    a, b, again = (call.argv[-1] for call in sandbox.calls)
    assert a == again != b
    assert fits_socket_budget(f"/tmp/hbh-4294967294-{a}", socket_dir_budget("linux"))  # no-tmp: ok — a length, not a path


def test_screenshot_is_copied_out_by_bytes(sandbox, tmp_path):
    png = b"\x89PNG\r\n\x1a\nfake"
    sandbox.reply = (0, b"2\n" + base64.b64encode(png), b"")
    shot = "/home/pn/.config/browser-harness/tmp/shot.jpg"
    out = hs.copy_screenshot(["/img/logo.png", shot, "/etc/passwd", shot], 12.0, tmp_path / "shots")
    assert out and Path(out).read_bytes() == png and Path(out).parent == tmp_path / "shots"
    assert out.endswith(".jpg")  # the suffix of the path the sandbox picked
    call, = sandbox.calls  # one exec, whatever the number of paths; non-images and repeats never reach it
    assert call.argv[3:] == ["hermes-shot", "14", str(hs._SHOT_MAX_BYTES), "/img/logo.png", shot]


def test_screenshot_copy_looks_at_a_bounded_number_of_paths(sandbox, tmp_path):
    """Printed page HTML names hundreds of image paths: still one exec, of the paths printed last."""
    sandbox.reply = (3, b"", b"")
    paths = [f"/img/{n}.png" for n in range(500)]
    assert hs.copy_screenshot(paths, 5.0, tmp_path) is None
    call, = sandbox.calls
    assert call.argv[6:] == paths[:hs._SHOT_CANDIDATES]


def test_screenshot_copies_on_the_host_are_pruned(sandbox, tmp_path):
    sandbox.reply = (0, b"1\n" + base64.b64encode(b"img"), b"")
    shots = tmp_path / "shots"
    shots.mkdir()
    for n in range(hs._SHOT_COPIES_KEPT + 5):
        (shots / f"sandbox-{1000 + n}-old.png").write_bytes(b"old")
    out = hs.copy_screenshot(["/tmp/shot.png"], 5.0, shots)
    kept = sorted(p.name for p in shots.iterdir())
    assert len(kept) == hs._SHOT_COPIES_KEPT and Path(out).name in kept
    assert "sandbox-1000-old.png" not in kept and f"sandbox-{1000 + hs._SHOT_COPIES_KEPT + 4}-old.png" in kept


def test_screenshot_copy_refuses_more_than_the_limit(sandbox, tmp_path, monkeypatch):
    monkeypatch.setattr(hs, "_SHOT_MAX_BYTES", 8)
    sandbox.reply = (0, b"1\n" + base64.b64encode(b"\x89PNG" + b"x" * 20), b"")
    assert hs.copy_screenshot(["/tmp/big.png"], 5.0, tmp_path) is None


@pytest.mark.platforms("linux")  # the scripts run in the Linux sandbox: GNU timeout, stat -c, base64
def test_shot_script_refuses_symlinks_and_bounds_its_read(tmp_path):
    """A fresh symlink to a large old file must not pass the age/size checks (they would read the link)."""
    big = tmp_path / "old.png"
    big.write_bytes(b"x" * 4096)
    os.utime(big, (0, 0))
    link = tmp_path / "x.png"
    link.symlink_to(big)

    def shot(max_bytes, *paths):
        return subprocess.run(["bash", "-c", hs._SHOT_SCRIPT, "hermes-shot", "60", str(max_bytes), *map(str, paths)],
                              capture_output=True, timeout=30, check=False)
    assert shot(100_000, link).returncode == 3
    assert shot(100_000, big).returncode == 3  # old
    fresh = tmp_path / "fresh.png"
    fresh.write_bytes(b"y" * 50)
    # The first usable path of several wins, and the script says which one it was.
    ok = shot(100, tmp_path / "missing.png", link, big, fresh, tmp_path / "later.png")
    position, _, encoded = ok.stdout.partition(b"\n")
    assert ok.returncode == 0 and position == b"4" and base64.b64decode(encoded) == b"y" * 50
    assert shot(10, fresh).returncode == 3
    alias = tmp_path / "alias.png"
    alias.symlink_to(fresh)
    assert shot(100, alias).returncode == 3  # a link is never followed, whatever it points at


def test_screenshot_copy_skips_stale_and_non_images(sandbox, tmp_path):
    sandbox.reply = (3, b"", b"")
    assert hs.copy_screenshot(["/tmp/old.png"], 5.0, tmp_path) is None
    assert hs.copy_screenshot(["/etc/passwd"], 5.0, tmp_path) is None
    assert len(sandbox.calls) == 1  # the non-image path never reaches the sandbox


# ── browser_exec wiring ────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def no_host_harness(monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("the host harness must never launch under harness_placement: sandbox")
    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", boom)
    monkeypatch.setattr(bu_cli, "_placement_cfg", lambda: {"harness_placement": "sandbox"})
    monkeypatch.setattr(bu_cli, "_sandbox_exec_refusal", lambda code: None)
    monkeypatch.setattr(bs, "get_session_info", lambda key, **kw: dict(_SANDBOX_INFO))


def test_browser_exec_runs_in_sandbox_and_never_on_host(no_host_harness, monkeypatch, tmp_path):
    seen = {}

    def fake_run(code, info, **kw):
        seen.update(kw, code=code)
        return {"timed_out": False, "stdout": "hi /home/pn/shot.png\n", "stderr": "", "returncode": 0, "workspace": "~/ws",
                "created_targets": ["T1"], "cdp_url": "ws://host-forward"}

    recorded = []
    monkeypatch.setattr(hs, "route_refusal", lambda local, cdp_env_set: None)
    monkeypatch.setattr(hs, "run", fake_run)
    monkeypatch.setattr(hs, "copy_screenshot", lambda paths, age, dest: None)
    monkeypatch.setattr(bu_cli, "record_session_created_targets",
                        lambda key, targets, cdp_url: recorded.append((key, targets, cdp_url)))
    out = json.loads(bu_cli.browser_exec("print('hi')", session="r7k2", task_id="t"))
    assert out["success"] and out["harness"] == "sandbox" and out["session"] == "r7k2" and "hi" in out["output"]
    assert seen["code"] == bu_cli._OWN_TAB_PREAMBLE + "print('hi')" and seen["session"] == "r7k2"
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
    monkeypatch.setattr(bu_cli, "_placement_cfg", lambda: {"harness_placement": "container"})
    assert "harness_placement" in json.loads(bu_cli.browser_exec("print(1)"))["error"]


def test_browser_exec_records_a_timed_out_calls_tabs(no_host_harness, monkeypatch):
    recorded = []
    monkeypatch.setattr(hs, "route_refusal", lambda local, cdp_env_set: None)
    monkeypatch.setattr(hs, "run", lambda code, info, **kw: {
        "timed_out": True, "stdout": "", "stderr": "", "returncode": 124, "workspace": "~/ws",
        "created_targets": ["T9"], "cdp_url": "ws://fwd"})
    monkeypatch.setattr(bu_cli, "record_session_created_targets",
                        lambda key, targets, cdp_url: recorded.append(targets))
    out = json.loads(bu_cli.browser_exec("print(1)", session="s1", task_id="t"))
    assert "timed out" in out["error"] and recorded == [["T9"]]


def test_browser_exec_sandbox_needs_the_sandbox_approval(no_host_harness, monkeypatch):
    monkeypatch.setattr(hs, "route_refusal", lambda local, cdp_env_set: None)
    monkeypatch.setattr(bu_cli, "_sandbox_exec_refusal", lambda code: bu_cli.tool_error("denied by approver"))
    monkeypatch.setattr(hs, "run", lambda *a, **k: pytest.fail("ran without approval"))
    assert "denied by approver" in json.loads(bu_cli.browser_exec("print(1)"))["error"]


def test_sandbox_approval_uses_the_terminal_backend_not_local(monkeypatch):
    seen = {}

    def guard(code, env_type, has_host_access=False, tool="execute_code"):
        seen.update(code=code, env_type=env_type, host=has_host_access, tool=tool)
        return {"approved": True}
    monkeypatch.setattr(bu_cli, "check_execute_code_guard", guard)
    monkeypatch.setattr("tools.terminal_tool._get_env_config", lambda: {"env_type": "docker"})
    monkeypatch.setattr("tools.terminal_tool._docker_has_host_access", lambda cfg: True)
    assert bu_cli._sandbox_exec_refusal("print(1)") is None
    assert seen == {"code": "print(1)", "env_type": "docker", "host": True, "tool": "browser_exec"}


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    """A real config.yaml in a fresh home: nothing loaded before, so there are no last good settings."""
    import hermes_cli.config as cfg
    from browser import session_cloud
    from hermes_cli import config_effective, managed_scope
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group",
                        lambda *a, **k: pytest.fail("host harness launched"))

    def write(text):
        (home / "config.yaml").write_text(text, encoding="utf-8")
        cfg._LOAD_CONFIG_CACHE.clear()
        cfg._RAW_CONFIG_CACHE.clear()
        config_effective._EFFECTIVE_CACHE.clear()
        managed_scope.invalidate_managed_cache()
        session_cloud.reset_caches()
    config_effective._LAST_GOOD_USER_RAW.clear()
    return write


_BROKEN = "terminal: {backend: docker\n"  # an unclosed mapping: config.yaml does not parse


def test_a_broken_config_that_names_the_setting_is_refused_on_an_isolated_backend(config_file):
    """The reader serves defaults for a file it cannot parse; an opt-in written in that file must not read as host."""
    config_file("browser:\n  harness_placement: sandbox\n" + _BROKEN)
    out = json.loads(bu_cli.browser_exec("print(1)"))
    assert "config.yaml could not be read" in out["error"] and "harness_placement" in out["error"]


def test_a_broken_config_keeps_the_last_good_placement(config_file):
    config_file("browser:\n  harness_placement: sandbox\n")
    assert bu_cli._placement_cfg() == {"harness_placement": "sandbox"}
    config_file("browser:\n  harness_placement: sandbox\n" + _BROKEN)
    assert bu_cli._placement_cfg() == {"harness_placement": "sandbox"}


def test_a_broken_config_without_the_setting_changes_nothing(config_file):
    """Nobody who never set the option is refused: their broken file still reads as host, as before."""
    config_file("browser:\n  headed: false\n" + _BROKEN)
    assert hs.placement(bu_cli._placement_cfg()) == hs.HOST


@pytest.mark.parametrize("terminal_env", [None, "local"])
@pytest.mark.parametrize("routed", [False, True])
def test_a_local_backend_the_broken_file_would_have_overridden_is_no_proof(config_file, monkeypatch, terminal_env, routed):
    """After a restart: ``terminal.backend: docker`` is in the file that does not parse, so TERMINAL_ENV is unset
    (it defaults to local) or stale, and with a routed profile it is the launch profile's."""
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
    from tools import terminal_tool
    monkeypatch.setattr(terminal_tool, "_terminal_config_bridge_attempted", False)
    monkeypatch.delenv("TERMINAL_ENV")
    if terminal_env:
        monkeypatch.setenv("TERMINAL_ENV", terminal_env)
    config_file("terminal:\n  backend: docker\nbrowser:\n  harness_placement: sandbox\nmodel: {default: x\n")
    token = set_hermes_home_override(get_hermes_home()) if routed else None
    try:
        out = json.loads(bu_cli.browser_exec("print(1)"))
    finally:
        if token is not None:
            reset_hermes_home_override(token)
    assert "config.yaml could not be read" in out["error"]


def test_a_broken_config_under_a_bound_local_terminal_policy_reads_as_host(config_file):
    """A bound policy was built from a file that parsed: local there is the operator's, with no sandbox to run in.
    One that could not be built says nothing."""
    from terminal_backends.terminal_scope import TerminalPolicyRefusal, reset_terminal_scope, set_terminal_scope
    config_file("browser:\n  harness_placement: sandbox\n" + _BROKEN)
    for policy, refused in (({"TERMINAL_ENV": "local"}, False), ({"TERMINAL_ENV": "docker"}, True),
                            (TerminalPolicyRefusal("cannot parse"), True)):
        token = set_terminal_scope(policy)
        try:
            if refused:
                with pytest.raises(hs.SandboxHarnessError, match="could not be read"):
                    bu_cli._placement_cfg()
            else:
                assert hs.placement(bu_cli._placement_cfg()) == hs.HOST
        finally:
            reset_terminal_scope(token)


def test_a_config_that_cannot_be_opened_is_refused_on_an_isolated_backend(config_file, monkeypatch):
    from hermes_cli import config_effective

    def denied(path):
        raise PermissionError(13, "Permission denied", str(path))
    config_file("browser:\n  headed: false\n")
    monkeypatch.setattr(config_effective, "read_config_doc", denied)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: denied(self))
    with pytest.raises(hs.SandboxHarnessError, match="could not be read"):
        bu_cli._placement_cfg()


def test_the_config_template_comment_is_not_a_setting(config_file):
    """Every new config.yaml starts from the template, which names the key in a comment: such a file,
    broken, still reads as host for someone who never set the option."""
    config_file("browser:\n  # harness_placement: host\n  headed: false\n" + _BROKEN)
    assert hs.placement(bu_cli._placement_cfg()) == hs.HOST
    # Only a whole comment line is skipped: a "#" inside a value does not hide a setting after it.
    config_file('browser: {note: "#1", harness_placement: sandbox}\n' + _BROKEN)
    with pytest.raises(hs.SandboxHarnessError, match="could not be read"):
        bu_cli._placement_cfg()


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


# ── what the host path already guarantees holds in the sandbox path ────────────────────────────────────

@pytest.fixture
def sandboxed_exec(sandbox, routes, no_host_harness, monkeypatch):
    """browser_exec through the real sandbox run, up to the exec into the (fake) sandbox."""
    monkeypatch.setattr(bu_cli, "build_browser_env", dict)
    monkeypatch.setattr(bu_cli, "record_session_created_targets", lambda *a, **k: None)
    sandbox.reply = (0, b"ok\n", _report())
    return sandbox


def test_each_conversation_drives_its_own_tab_of_the_shared_sandbox_daemon(sandboxed_exec):
    """Calls without a session share one daemon in the sandbox; the owner keeps their tabs apart."""
    for conversation in ("conv-a", "conv-b", "conv-a"):
        assert json.loads(bu_cli.browser_exec("print(1)", task_id="t", conversation=conversation))["success"]
    a, b, a_again = (call.child_env.get("BH_OWNER") for call in sandboxed_exec.calls)
    assert a and b and a != b and a == a_again
    assert "conv-a" not in a  # hashed: the harness shows a plain owner in the tab title
    json.loads(bu_cli.browser_exec("print(1)", session="r7k2", task_id="t", conversation="conv-a"))
    named = sandboxed_exec.calls[-1].child_env
    assert named["BU_NAME"] == "r7k2" and "BH_OWNER" not in named


def test_a_person_holding_the_bots_screen_fences_the_sandboxed_harness(sandboxed_exec):
    """The sandbox's browser is the one on the bot's screen: while a person has taken it over nothing runs."""
    from bots.desktop import lease
    lease.acquire("viewer-1")
    try:
        out = json.loads(bu_cli.browser_exec("print(page_info())", task_id="t"))
    finally:
        lease.release("viewer-1")
    assert out["code"] == "human_has_control" and not out["success"]
    assert sandboxed_exec.calls == []
    assert json.loads(bu_cli.browser_exec("print(1)", task_id="t"))["success"]  # handed back: runs again


@pytest.fixture
def screen_starts_with_the_session(sandboxed_exec, monkeypatch):
    """As on a first call: no screen is published until the session layer has started it."""
    from bots.desktop import runtime
    events = []

    def get_session_info(key, **kw):
        events.append("session")
        return dict(_SANDBOX_INFO)
    monkeypatch.setattr(bs, "get_session_info", get_session_info)
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":20"} if events else {})
    return events


def test_a_takeover_during_the_run_discards_the_result_but_records_its_tabs(screen_starts_with_the_session,
                                                                            sandboxed_exec, monkeypatch):
    from bots.desktop import lease
    recorded = []
    monkeypatch.setattr(bu_cli, "record_session_created_targets", lambda key, targets, cdp_url: recorded.append(targets))
    sandboxed_exec.reply = (0, b"the page a person is typing into\n", _report("T3"))
    run_in = streams.run_in

    def taken_over_meanwhile(*a, **kw):
        lease.acquire("viewer-1")
        return run_in(*a, **kw)
    monkeypatch.setattr(streams, "run_in", taken_over_meanwhile)
    try:
        out = json.loads(bu_cli.browser_exec("print(page_info())", task_id="t"))
    finally:
        lease.release("viewer-1")
    assert out["code"] == "human_has_control" and "typing into" not in json.dumps(out)
    assert recorded == [["T3"]]


def test_a_takeover_while_the_browser_starts_runs_nothing(screen_starts_with_the_session, sandboxed_exec,
                                                          monkeypatch):
    from bots.desktop import lease
    get_session_info = bs.get_session_info

    def taken_over_during_the_start(key, **kw):
        lease.acquire("viewer-1")
        return get_session_info(key)
    monkeypatch.setattr(bs, "get_session_info", taken_over_during_the_start)
    try:
        out = json.loads(bu_cli.browser_exec("print(page_info())", task_id="t"))
    finally:
        lease.release("viewer-1")
    assert out["code"] == "human_has_control" and sandboxed_exec.calls == []


def test_a_stop_requested_while_the_browser_starts_runs_nothing(sandboxed_exec, monkeypatch):
    stop = []

    def get_session_info(key, **kw):
        stop.append(True)  # the user pressed stop while the sandbox browser came up
        return dict(_SANDBOX_INFO)
    monkeypatch.setattr(bs, "get_session_info", get_session_info)
    monkeypatch.setattr(bu_cli, "hard_stop_pending", lambda: bool(stop))
    out = json.loads(bu_cli.browser_exec("print(1)", task_id="t"))
    assert "stop was requested" in out["error"] and sandboxed_exec.calls == []


def test_a_route_lookup_that_fails_is_a_refusal(sandboxed_exec, monkeypatch):
    """A provider or override that cannot be looked up is not "none configured"."""
    from browser import session_cloud

    def unknown_provider():
        raise ValueError("unknown browser.cloud_provider 'browserbsae'")
    monkeypatch.setattr(session_cloud, "get_cloud_provider", unknown_provider)
    out = json.loads(bu_cli.browser_exec("print(1)", task_id="t"))
    assert "could not confirm" in out["error"] and "browserbsae" in out["error"] and sandboxed_exec.calls == []


def test_the_sandbox_path_keeps_the_url_policy_and_the_session_name_check(sandboxed_exec, monkeypatch):
    out = json.loads(bu_cli.browser_exec("print(1)", session="bad name!", task_id="t"))
    assert "Invalid session name" in out["error"]
    monkeypatch.setattr(bu_cli, "_code_url_verdict", lambda code: bu_cli._CodeUrlVerdict("Blocked: unsafe URL", False))
    assert json.loads(bu_cli.browser_exec("new_tab('http://x')", task_id="t"))["error"] == "Blocked: unsafe URL"
    assert sandboxed_exec.calls == []


def test_an_operator_cdp_endpoint_in_the_environment_is_refused(sandbox, routes, no_host_harness, monkeypatch):
    """Through the real harness environment, not a stand-in for it."""
    monkeypatch.setattr(bs, "get_session_info", lambda key, **kw: pytest.fail("a session was asked for"))
    monkeypatch.setenv("BU_CDP_WS", "ws://127.0.0.1:9/devtools/browser/x")
    assert "BU_CDP_" in json.loads(bu_cli.browser_exec("print(1)", task_id="t"))["error"]


def test_a_sandbox_that_is_gone_is_an_error_not_a_host_run(routes, no_host_harness, monkeypatch):
    """The real exec_target: the container stopped after the session was made."""
    from bots.desktop import runtime
    monkeypatch.setattr(bu_cli, "build_browser_env", dict)
    monkeypatch.setattr(runtime, "_sandbox_env", lambda create: None)
    assert "sandbox is not running" in json.loads(bu_cli.browser_exec("print(1)", task_id="t"))["error"]


def test_an_exec_that_never_returns_is_reported_as_a_timeout(sandboxed_exec, monkeypatch):
    """Its tabs are still recorded: the wrapper had printed them before the exec was given up on."""
    recorded = []
    monkeypatch.setattr(bu_cli, "record_session_created_targets", lambda key, targets, cdp_url: recorded.append(targets))

    def hangs(env, argv, **kw):
        raise subprocess.TimeoutExpired(argv, kw["timeout"], output=b"partial",
                                        stderr=_report("T7").replace(_MARK, hs._REPORT_MARKER.encode() + argv[-2].encode()))
    monkeypatch.setattr(streams, "run_in", hangs)
    assert "timed out after 5s" in json.loads(bu_cli.browser_exec("print(1)", task_id="t", timeout_s=5))["error"]
    assert recorded == [["T7"]]


def test_no_browser_is_started_for_a_route_the_sandbox_cannot_serve(sandboxed_exec, routes, monkeypatch):
    """The real profile and Lightpanda start on the host: refused before the session layer launches one."""
    monkeypatch.setattr(bs, "get_session_info", lambda key, **kw: pytest.fail("a session was asked for"))
    for route in ("real_profile", "lightpanda"):
        routes[route] = True
        out = json.loads(bu_cli.browser_exec("print(1)", task_id="t"))
        routes[route] = False
        assert "harness_placement: host" in out["error"]
    assert sandboxed_exec.calls == []


def test_nobody_is_asked_to_approve_a_call_the_route_refuses(sandboxed_exec, routes, monkeypatch):
    routes["lightpanda"] = True
    monkeypatch.setattr(bu_cli, "_sandbox_exec_refusal", lambda code: pytest.fail("asked for approval"))
    assert "browser.engine" in json.loads(bu_cli.browser_exec("print(1)"))["error"]


def test_sandbox_approval_denial_carries_the_policy_stop_and_honours_a_stop(monkeypatch):
    from tools.results import POLICY_STOP_KEY, policy_stop_fields
    denied = {"approved": False, "message": "BLOCKED by policy", POLICY_STOP_KEY: True}
    monkeypatch.setattr("tools.terminal_tool._get_env_config", lambda: {"env_type": "docker"})
    monkeypatch.setattr(bu_cli, "check_execute_code_guard", lambda *a, **k: denied)
    out = json.loads(bu_cli._sandbox_exec_refusal("print(1)"))
    assert out["error"] == "BLOCKED by policy"
    assert policy_stop_fields(denied) and policy_stop_fields(out) == policy_stop_fields(denied)
    monkeypatch.setattr(bu_cli, "check_execute_code_guard", lambda *a, **k: {"approved": True})
    monkeypatch.setattr(bu_cli, "hard_stop_pending", lambda: True)
    assert "stop was requested" in json.loads(bu_cli._sandbox_exec_refusal("print(1)"))["error"]


def test_the_approval_prompt_says_where_the_script_runs(monkeypatch):
    """Where the sandboxed harness is shown for approval (ssh, docker with host mounts), not "on this host"."""
    from approval import gate
    shown = []

    def decide(gate_spec, **kw):
        shown.append(kw["description"])
        return {"approved": True}
    monkeypatch.setattr(gate, "_human_decision", decide)
    monkeypatch.setattr(gate, "_bypass_honoured", lambda mode: False)
    monkeypatch.setattr(gate, "_unattended_contexts", list)
    monkeypatch.setattr(gate, "_presence", lambda: (None, False, True, False))  # a messaging session
    monkeypatch.setattr(gate, "_is_local_viewer_turn", lambda: False)
    monkeypatch.setattr(gate, "is_approved", lambda session_key, pattern_key: False)
    gate.check_execute_code_guard("print(1)", "ssh", tool="browser_exec")
    gate.check_execute_code_guard("print(1)", "local", tool="browser_exec")
    assert len(shown) == 2, shown
    assert "inside the terminal sandbox" in shown[0] and "on this host" not in shown[0]
    assert "on this host (never inside the terminal sandbox)" in shown[1]


def test_a_sandbox_timeout_warns_against_repeating_the_action(sandboxed_exec):
    sandboxed_exec.reply = (124, b"", _report(status=hs._STATUS_TIMEOUT))
    error = json.loads(bu_cli.browser_exec("click(1, 1)", task_id="t"))["error"]
    assert "timed out" in error and "Do not repeat an action" in error


def test_the_host_path_still_checks_the_session_name_after_the_approval(monkeypatch):
    """With the default placement browser_exec answers as before: the approval decides before the name is read."""
    monkeypatch.setattr(bu_cli, "_placement_cfg", dict)
    monkeypatch.setattr(bu_cli, "_exec_refusal", lambda code, verdict, task_id: (bu_cli.tool_error("not approved"), None))
    assert json.loads(bu_cli.browser_exec("print(1)", session="bad name!"))["error"] == "not approved"
