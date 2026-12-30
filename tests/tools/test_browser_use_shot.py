"""browser_exec ``capture_screenshot()`` on a hidden tab (tools/browser_use_shot.py).

Chrome draws no frame for a hidden tab, and Browser Use cloud never answers a png
``Page.captureScreenshot`` for one, so the harness helper hung for its 60 s IPC timeout.
``browser_exec`` below runs the real harness CLI it launches in production; only the daemon transport
is faked.
"""
import json
import os
import sys
import textwrap
from types import SimpleNamespace

import pytest
from PIL import Image

import tools.browser_use_cli as bu_cli
import tools.browser_use_shot as bu_shot
from bots.desktop import lease, placement, runtime, sandbox_host
from browser import launcher, lightpanda, session_sandbox
from browser import session as bs
from browser import session_cloud as bs_cloud
from terminal_backends import streams

# sitecustomize on the harness's PYTHONPATH: the real browser_harness CLI runs, only its daemon transport is
# faked. A png Page.captureScreenshot on a hidden target raises the harness's own IPC timeout.
_FAKE_TRANSPORT = textwrap.dedent("""\
    import base64, io, json, os
    from PIL import Image
    import browser_harness.helpers as h

    LOG = os.environ["FAKE_CDP_LOG"]
    state = {"hidden": True, "activate_works": os.environ["FAKE_ACTIVATE_WORKS"] == "1"}

    def log(entry):
        with open(LOG, "a") as f:
            f.write(json.dumps(entry) + "\\n")

    def image(fmt):
        buf = io.BytesIO()
        Image.new("RGB", (8, 6), "red").save(buf, format=fmt.upper())
        return base64.b64encode(buf.getvalue()).decode()

    def cdp(method, session_id=None, _response_timeout=5.0, **params):
        log({"method": method, "timeout": _response_timeout, **params})
        if method == "Runtime.evaluate":
            return {"result": {"value": "hidden" if state["hidden"] else "visible"}}
        if method == "Target.activateTarget":
            if not state["activate_works"]:
                raise RuntimeError("Target.activateTarget wasn't found")
            state["hidden"] = False
            return {}
        if method == "Target.createTarget":
            return {"targetId": "T2"}
        if method == "Target.attachToTarget":
            return {"sessionId": "S2"}
        if method == "Page.navigate":
            return {}
        if method == "Page.captureScreenshot":
            if params.get("format") == "png" and state["hidden"]:
                raise h._IPCResponseTimeout(f"{method} timed out after {_response_timeout:g}s")
            return {"data": image(params["format"])}
        raise AssertionError(method)

    h.cdp = cdp
    def send(req, **kwargs):
        if req.get("meta") == "tabs":
            return {"tabs": [{"targetId": tid} for tid in state.get("live", ["T1"])]}
        if req.get("meta") == "current_tab" or req.get("method") == "Page.captureScreenshot":
            h.ipc.state_path(h.NAME).write_text(json.dumps({
                h.OWNER: {"current": "IMPLICIT", "created": ["IMPLICIT"]},
                "sibling": {"current": "OTHER", "created": ["OTHER"]},
            }))
            state["live"] = ["T1", "IMPLICIT"]
            return {"targetId": "IMPLICIT", "url": "about:blank", "title": ""}
        if req.get("meta") != "new_tab":
            return {}
        # The first state publication was lost; the reused tab already existed in Chrome.
        tid = "T1" if req["reuse"] and not state.get("navigated") else "T2"
        state["navigated"] = True
        h.ipc.state_path(h.NAME).write_text(json.dumps({h.OWNER: {
            "tabs": ["T1", "T2"], "created": [tid], "current": tid,
        }}))
        if req.get("lose_reply"):
            raise TimeoutError("reply lost after allocation")
        return {"target_id": tid}

    h._send = send
    h.current_tab = lambda: {"targetId": "T1", "target_id": "T1", "url": "about:blank", "title": ""}
    import browser_harness.admin as admin, browser_harness.telemetry as telemetry
    admin.ensure_daemon = admin.print_update_banner = lambda *a, **k: None
    admin.daemon_alive = lambda *a, **k: True
    admin.daemon_browser_kind = lambda *a, **k: os.environ.get("FAKE_DAEMON_KIND") or None
    telemetry.is_enabled = lambda: False
    telemetry.capture_cli_event = lambda *a, **k: None
""")


@pytest.fixture
def run_exec(monkeypatch, tmp_path):
    """browser_exec on the local or cloud-provider route; the real harness CLI with the fake transport above."""
    monkeypatch.delenv("BU_NAME", raising=False)
    monkeypatch.delenv("BU_AUTOSPAWN", raising=False)
    monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: "")
    monkeypatch.setattr("browser.session_cdp.get_cdp_override_raw", lambda: "")
    monkeypatch.setattr(bu_cli, "_attach_vault_supervisor", lambda env, task_id: None)
    monkeypatch.setattr(bu_cli, "_exec_route_is_sidecar", {}, raising=False)
    monkeypatch.setattr(bu_cli, "_driven_daemons", {})
    fake_dir = tmp_path / "fake_transport"
    fake_dir.mkdir()
    (fake_dir / "sitecustomize.py").write_text(_FAKE_TRANSPORT, encoding="utf-8")
    site_dir = bu_cli._harness_site_dir()
    monkeypatch.setattr(bu_cli, "_harness_site_dir", lambda: os.pathsep.join([str(fake_dir), site_dir]))
    # tests/tools/conftest.py hides the CLI; this is _find_cli()'s production command
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, "-m", "browser_harness.run"])
    log = tmp_path / "cdp.jsonl"

    def run(activate_works: bool, cloud: bool = False, code: str = "print(capture_screenshot({shot!r}))",
            autospawn_daemon_kind: str = "", session: dict | None = None):
        monkeypatch.setattr(bs_cloud, "get_cloud_provider", (lambda: object()) if cloud else (lambda: None))
        if autospawn_daemon_kind:  # direct-API Browser Use config: the harness picks its own browser
            monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: SimpleNamespace(name="browser-use"))
            monkeypatch.setattr(bu_cli, "_use_gateway", lambda cfg: False)
            monkeypatch.setattr(bu_cli, "_browser_use_api_key_set", lambda: True)
        monkeypatch.setenv("FAKE_DAEMON_KIND", autospawn_daemon_kind)
        monkeypatch.setattr(bs, "get_session_info",
                            lambda key: session or {"cdp_url": f"ws://127.0.0.1:47000/devtools/browser/{key}",
                                                    "features": {} if cloud else {"local": True}})
        monkeypatch.setenv("FAKE_CDP_LOG", str(log))
        monkeypatch.setenv("FAKE_ACTIVATE_WORKS", "1" if activate_works else "0")
        shot = tmp_path / "shot.png"
        result = bu_cli.browser_exec(code.format(shot=str(shot)), task_id="t", timeout_s=60)
        if not isinstance(result, str):  # a native screenshot result (image attached)
            result = json.dumps({"success": True, "screenshot_path": str(shot)})
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return json.loads(result), shot, calls

    return run


@pytest.mark.parametrize("as_path", [False, True], ids=["str", "pathlib"])
def test_hidden_tab_screenshot_on_the_users_chrome_never_switches_their_tab(run_exec, as_path):
    # a pathlib.Path on the jpeg fallback, where the extension decides the re-encode
    code = "from pathlib import Path\nprint(capture_screenshot(Path({shot!r})))" if as_path else \
        "print(capture_screenshot({shot!r}))"
    result, shot, calls = run_exec(True, code=code)

    assert result.get("success") is True, result.get("stderr") or result
    with Image.open(shot) as img:
        assert img.format == "PNG"  # the path says .png, so a jpeg fallback is re-encoded
    # the user's visible tab stays put: one bounded png, then jpeg, no activation
    assert "Target.activateTarget" not in [c["method"] for c in calls], calls
    shots = [c for c in calls if c["method"] == "Page.captureScreenshot"]
    assert [s["format"] for s in shots] == ["png", "jpeg"] and shots[0]["timeout"] <= 10, shots


@pytest.mark.parametrize("activate_works", [True, False], ids=["activated", "activation-unsupported"])
def test_hidden_tab_screenshot_on_a_cloud_browser_is_brought_to_front(run_exec, activate_works):
    result, shot, calls = run_exec(activate_works, cloud=True)

    assert result.get("success") is True, result.get("stderr") or result
    with Image.open(shot) as img:
        assert img.format == "PNG"
    shots = [c for c in calls if c["method"] == "Page.captureScreenshot"]
    assert shots[0]["format"] == "png" and shots[0]["timeout"] <= 10, shots
    assert [c["method"] for c in calls].index("Target.activateTarget") < calls.index(shots[0])
    if activate_works:  # the tab was brought to the front, so png answered first time
        assert len(shots) == 1
    else:  # png never comes for a hidden tab: one bounded png, then jpeg
        assert [s["format"] for s in shots] == ["png", "jpeg"]


@pytest.mark.parametrize("cloud", [True, False], ids=["cloud", "local"])
def test_new_tab_is_brought_to_front_only_on_a_cloud_browser(run_exec, cloud):
    result, _, calls = run_exec(True, cloud=cloud, code="print('TAB', new_tab())")

    assert result.get("success") is True, result.get("stderr") or result
    assert "TAB T2" in result.get("output", "") + result.get("stdout", ""), result
    activations = [c for c in calls if c["method"] == "Target.activateTarget"]
    # nobody watches a cloud browser; on the user's own Chrome the visible tab stays put
    assert activations == ([{"method": "Target.activateTarget", "timeout": 5.0, "targetId": "T2"}] if cloud else [])


def test_new_tab_tracks_creation_but_not_reuse_of_a_users_blank_tab(run_exec):
    result, _, _ = run_exec(True, code="""
import os
from pathlib import Path
log = Path(os.environ['HERMES_BROWSER_CREATED_TARGETS_FILE'])
before = log.read_text().splitlines()
assert new_tab('about:blank#first') == 'T1'
assert new_tab('about:blank#second') == 'T2'
print('CREATED', log.read_text().splitlines()[len(before):])
""")
    assert result.get("success") is True, result
    assert "CREATED ['T2']" in result.get("output", "") + result.get("stdout", ""), result


@pytest.mark.parametrize("request_code", ["dict(meta='current_tab')", "dict(method='Page.captureScreenshot')"])
def test_implicit_creation_is_attributed_once_to_the_requesting_owner(run_exec, request_code):
    result, _, _ = run_exec(True, code=f"""
import os
from pathlib import Path
import browser_harness.helpers as h
log = Path(os.environ['HERMES_BROWSER_CREATED_TARGETS_FILE'])
before = log.read_text().splitlines()
import json
h.ipc.state_path(h.NAME).write_text(json.dumps(dict([(h.OWNER, dict(current='CLOSED', created=['CLOSED']))])))
h._send({request_code})
h._send({request_code})
print('CREATED', log.read_text().splitlines()[len(before):])
""")
    assert result.get("success") is True, result
    assert "CREATED ['IMPLICIT']" in result.get("output", "") + result.get("stdout", ""), result


def test_creation_recovered_after_reply_loss_preserves_timeout(run_exec):
    result, _, _ = run_exec(True, code="""
import os
from pathlib import Path
import browser_harness.helpers as h
log = Path(os.environ['HERMES_BROWSER_CREATED_TARGETS_FILE'])
before = log.read_text().splitlines()
try:
    h._send(dict(meta='new_tab', reuse=False, lose_reply=True))
except TimeoutError:
    print('RECOVERED', log.read_text().splitlines()[len(before):])
""")
    assert result.get("success") is True, result
    assert "RECOVERED ['T2']" in result.get("output", "") + result.get("stdout", ""), result


def test_cloud_new_tab_survives_a_provider_rejecting_activation(run_exec):
    result, _, calls = run_exec(False, cloud=True, code="print('TAB', new_tab())")

    assert result.get("success") is True, result.get("stderr") or result
    assert "TAB T2" in result.get("output", "") + result.get("stdout", ""), result
    assert [c["targetId"] for c in calls if c["method"] == "Target.activateTarget"] == ["T2"]


@pytest.mark.parametrize("daemon_kind", ["local", "cloud"])
def test_autospawn_route_activates_only_when_the_harness_actually_reached_cloud(run_exec, daemon_kind):
    # BU_AUTOSPAWN attaches to a local Chrome that is already listening instead of provisioning a cloud
    # browser: the configured cloud intent says nothing about which browser the daemon is driving.
    code = "print(capture_screenshot({shot!r})); print('TAB', new_tab())"
    result, _, calls = run_exec(True, code=code, autospawn_daemon_kind=daemon_kind)

    assert result.get("success") is True, result.get("stderr") or result
    activations = [c["targetId"] for c in calls if c["method"] == "Target.activateTarget"]
    assert activations == (["T1", "T2"] if daemon_kind == "cloud" else []), calls


_CDP = "ws://127.0.0.1:47000/devtools/browser/t"


@pytest.fixture
def local_session(monkeypatch):
    """The record browser.session really creates; only the screen, the settings and the launches are faked."""
    def create(display="", user_data_dir="", real_profile=False, engine_lightpanda=False, sandbox=False):
        def screen(value):
            monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": value} if value else {})
        screen(display)
        monkeypatch.setattr(lease, "human_holds", lambda: False)
        monkeypatch.setattr(runtime, "tool_placement", lambda: placement.TERMINAL if sandbox else placement.GATEWAY)
        monkeypatch.setattr(bs, "ensure_screen_for_headed_chromium", lambda: None)
        monkeypatch.setattr(bs_cloud, "user_data_dir", lambda: user_data_dir)
        monkeypatch.setattr("browser.session_real_profile.real_profile_cdp",
                            lambda: (_CDP if real_profile else None, None))
        monkeypatch.setattr(lightpanda, "using_lightpanda_engine", lambda: engine_lightpanda)
        monkeypatch.setattr(lightpanda, "launch_lightpanda",
                            lambda name, **kw: (SimpleNamespace(cdp_url=_CDP, port=47000), None))
        monkeypatch.setattr(launcher, "launch_chromium", lambda key, **kw: (SimpleNamespace(cdp_url=_CDP, pid=1), None))
        monkeypatch.setattr(runtime, "_sandbox_env", lambda create=False: object())
        monkeypatch.setattr(sandbox_host, "_user_for", lambda env: None)
        monkeypatch.setattr(sandbox_host, "browser_profile_dir", lambda env: "/bot/browser-profile")
        monkeypatch.setattr(session_sandbox, "_live_devtools", lambda *a: (47000, "/devtools/browser/t"))
        monkeypatch.setattr(streams, "forward_port", lambda env, port, user=None: port)
        return bs._create_local_session("t"), screen
    return create


_ON_HOST_AND_SANDBOX = pytest.mark.parametrize("sandbox", [False, True], ids=["host", "sandbox"])
_EACH_TAB_HELPER = pytest.mark.parametrize("code, methods, tab", [
    # goto_url asks the page nothing: its JS thread may be busy or behind a dialog right after a navigation
    ("goto_url('https://example.com/')", ["Page.navigate", "Target.activateTarget"], "T1"),
    ("new_tab('https://example.com/')", ["Page.navigate", "Target.activateTarget"], "T1"),  # reuses the blank tab
    ("new_tab()", ["Target.activateTarget"], "T2"),
    ("print(capture_screenshot({shot!r}))",
     ["Runtime.evaluate", "Target.activateTarget", "Page.captureScreenshot"], "T1"),
], ids=["goto_url", "new_tab-url", "new_tab", "screenshot"])


@_ON_HOST_AND_SANDBOX
@_EACH_TAB_HELPER
def test_the_bot_desktop_shows_the_agents_tab(run_exec, local_session, sandbox, code, methods, tab):
    """Regression for #146783: the agent worked in a background tab while the screen showed about:blank."""
    session, _ = local_session(display=":37", sandbox=sandbox)
    assert session["shared_profile"] is True
    result, _, calls = run_exec(True, code=code, session=session)

    assert result.get("success") is True, result.get("stderr") or result
    assert [c["method"] for c in calls] == methods
    assert [c["targetId"] for c in calls if c["method"] == "Target.activateTarget"] == [tab]


@_ON_HOST_AND_SANDBOX
@_EACH_TAB_HELPER
def test_a_takeover_during_the_call_keeps_the_persons_tab(
        run_exec, local_session, monkeypatch, sandbox, code, methods, tab):
    """The person may be typing a password on another tab: the running call works on, in the background."""
    session, _ = local_session(display=":37", sandbox=sandbox)
    # the last step before the harness starts, after run_fenced admitted the call
    monkeypatch.setattr(bu_cli, "_attach_vault_supervisor", lambda env, task_id: lease.acquire("viewer"))
    result, _, calls = run_exec(True, code=code, session=session)

    assert result.get("code") == "human_has_control", result
    assert {c["method"] for c in calls} == set(methods) - {"Target.activateTarget"}


@pytest.fixture
def other_profile(tmp_path):
    """Another profile whose agent works on the same screen as this one's."""
    other = str(tmp_path / "other")
    for home in (None, other):
        lease.bind_screen("vm-plugin", "vm-plugin:vm1", profile_key=home)
    return other


@_EACH_TAB_HELPER
def test_a_shared_screen_shows_the_agents_tab_while_no_one_holds_it(
        run_exec, local_session, other_profile, code, methods, tab):
    session, _ = local_session(display=":37")
    lease.acquire("viewer", profile_key=other_profile)
    lease.release("viewer", profile_key=other_profile)
    result, _, calls = run_exec(True, code=code, session=session)

    assert result.get("success") is True, result.get("stderr") or result
    assert [c["method"] for c in calls] == methods


@_ON_HOST_AND_SANDBOX
@_EACH_TAB_HELPER
def test_a_takeover_through_another_profile_keeps_the_persons_tab(
        run_exec, local_session, monkeypatch, other_profile, sandbox, code, methods, tab):
    """This profile's own lease file never shows that takeover: only the shared screen's does."""
    session, _ = local_session(display=":37", sandbox=sandbox)
    monkeypatch.setattr(bu_cli, "_attach_vault_supervisor",
                        lambda env, task_id: lease.acquire("viewer", profile_key=other_profile))
    result, _, calls = run_exec(True, code=code, session=session)

    assert result.get("code") == "human_has_control", result
    assert {c["method"] for c in calls} == set(methods) - {"Target.activateTarget"}


def test_the_harness_reads_the_lease_as_hermes_does(tmp_path):
    path = lease._path(None)
    assert bu_shot._agent_has_screen(str(path)) and not lease.human_holds()  # no file yet
    for change in (lambda: lease.acquire("viewer"), lambda: lease.release("viewer"),
                   lambda: path.write_text("{"), lambda: path.write_text("[]"), lambda: path.write_text("{}")):
        change()
        assert bu_shot._agent_has_screen(str(path)) is not lease.human_holds(), path.read_text()
    assert not bu_shot._agent_has_screen(str(tmp_path))  # unreadable
    assert not bu_shot._agent_has_screen(None)


@pytest.mark.parametrize("setup", [
    {},
    {"user_data_dir": "/pinned"},
    {"display": ":37", "user_data_dir": "/pinned"},  # may be attached to a Chromium open on the user's own screen
    {"display": ":37", "real_profile": True},
    {"display": ":37", "engine_lightpanda": True},
], ids=["throwaway", "pinned", "pinned-with-screen", "real-profile", "lightpanda"])
def test_a_browser_not_known_to_be_on_the_bot_desktop_keeps_its_visible_tab(run_exec, local_session, setup):
    session, screen = local_session(**setup)
    screen(":37")  # a Bot Desktop that starts after the browser did does not move the browser onto it
    result, _, calls = run_exec(
        True, code="goto_url('https://example.com/'); new_tab('https://example.com/'); new_tab()", session=session)

    assert result.get("success") is True, result.get("stderr") or result
    assert [c["method"] for c in calls] == ["Page.navigate", "Page.navigate"]


def test_cloud_goto_url_does_not_activate_and_new_tab_does_once(run_exec, public_dns):
    result, _, calls = run_exec(True, cloud=True, code="goto_url('https://example.com/'); new_tab('https://example.com/')")

    assert result.get("success") is True, result.get("stderr") or result
    assert [c["method"] for c in calls] == ["Page.navigate", "Page.navigate", "Target.activateTarget"]
