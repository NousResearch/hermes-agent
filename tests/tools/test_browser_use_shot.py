"""browser_exec ``capture_screenshot()`` on a hidden tab (tools/browser_use_shot.py).

Chrome draws no frame for a hidden tab, and Browser Use cloud never answers a png
``Page.captureScreenshot`` for one, so the harness helper hung for its 60 s IPC timeout.
``browser_exec`` below runs the real harness CLI it launches in production; only the daemon transport
is faked.
"""
import base64
import errno
import json
import os
import re
import stat
import sys
import textwrap
import time
from pathlib import Path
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
            if os.environ.get("FAKE_SHOT_JUNK") == "1":
                return {"data": base64.b64encode(b"not an image").decode()}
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
    monkeypatch.setenv("BH_HOME", str(tmp_path / "bh"))  # the harness's own scratch stays inside the test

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
        if not isinstance(result, str):  # a native screenshot result (image attached): its text part
            result = result["text_summary"]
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


def test_a_takeover_during_the_call_leaves_no_capture_behind(run_exec, local_session, monkeypatch):
    """The result is discarded: a takeover ends the call's captures too, whenever in the call it came."""
    session, _ = local_session(display=":37")
    earlier, _, _ = run_exec(True, code="print(capture_screenshot())", session=session)
    # after the script ran, before the fence looks again
    monkeypatch.setattr(bu_cli, "_record_driven_tab", lambda env, task_id: lease.acquire("viewer"))

    result, _, calls = run_exec(True, code="capture_screenshot()\nprint(capture_screenshot())", session=session)

    assert result.get("code") == "human_has_control", result
    assert [c["method"] for c in calls].count("Page.captureScreenshot") >= 3  # one earlier, two in this call
    assert _captures(_shot_folder()) == [os.path.basename(earlier["screenshot_path"])]
    assert list(_staging().iterdir()) == []


@pytest.mark.parametrize("handed_back", [False, True], ids=["still-held", "handed-back"])
@pytest.mark.parametrize("setup", [{"display": ":37"}, {"display": ":37", "user_data_dir": "/pinned"}],
                         ids=["bot-desktop", "pinned-profile"])
def test_a_capture_taken_after_a_takeover_never_enters_the_cache(
        run_exec, local_session, monkeypatch, tmp_path, setup, handed_back):
    """It may show their password, and a sandbox or a file sync can read the cache before the call ends."""
    session, _ = local_session(**setup)

    def take_over(env, task_id):
        lease.acquire("viewer")
        if handed_back:
            lease.release("viewer")
    monkeypatch.setattr(bu_cli, "_attach_vault_supervisor", take_over)
    seen = tmp_path / "seen.json"
    code = (f"import json, os\nshot = capture_screenshot()\n"
            f"open({str(seen)!r}, 'w').write(json.dumps([shot, os.listdir({str(_shot_folder())!r})]))")

    result, _, _ = run_exec(True, code=code, session=session)

    assert result.get("code") == "human_has_control", result
    shot, cached = json.loads(seen.read_text())
    assert os.path.isfile(shot) and Path(shot).parent != _shot_folder()
    assert cached == []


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


def _images():
    from hermes_constants import get_hermes_dir
    return get_hermes_dir("cache/images", "image_cache")


def _shot_folder():
    return _images() / "browser_exec"


def _staging():
    from hermes_constants import get_hermes_dir
    return get_hermes_dir("cache/.browser_exec_staging", ".browser_exec_staging")


def _captures(folder):
    return sorted(p.name for p in folder.glob("browser_exec_*.png"))


def _age(path, seconds_ago=7200):
    then = time.time() - seconds_ago
    os.utime(path, (then, then))


def test_no_path_captures_each_get_a_file_in_the_image_cache(run_exec):
    # The harness's temp dir is out of reach of gateway delivery and of vision_analyze on a remote
    # backend (#163825), and every capture there was the same shot.png.
    paths = []
    for _ in range(2):
        result, _, _ = run_exec(True, code="print(capture_screenshot())")
        assert result.get("success") is True, result.get("stderr") or result
        paths.append(result["screenshot_path"])

    assert len(set(paths)) == 2
    for path in paths:
        assert os.path.dirname(path) == str(_shot_folder())
        with Image.open(path) as img:
            assert img.format == "PNG"
    assert _captures(_shot_folder()) == sorted(os.path.basename(p) for p in paths)


def test_a_capture_with_a_path_stays_there(run_exec):
    result, shot, _ = run_exec(True)

    assert result["screenshot_path"] == str(shot)
    assert "agent_visible_screenshot_path" not in result
    assert _captures(_shot_folder()) == []


def test_the_image_cache_keeps_its_newest_twenty_captures(run_exec):
    folder = _shot_folder()
    folder.mkdir(parents=True, exist_ok=True)
    old = []
    for i in range(25):
        shot = folder / f"browser_exec_{i:032x}.png"
        shot.write_bytes(b"png")
        _age(shot, 7200 - i)
        old.append(shot.name)

    result, _, _ = run_exec(True, code="capture_screenshot()\nprint(capture_screenshot())")

    assert result.get("success") is True, result.get("stderr") or result
    kept = _captures(folder)
    new = [name for name in kept if name not in old]
    assert len(kept) == 20 and len(new) == 2
    assert sorted(set(kept) - set(new)) == old[-18:]


def test_a_burst_over_the_cap_keeps_every_fresh_capture(run_exec):
    # Another call may still return any of them; they go once no running call can.
    code = "first = capture_screenshot()\nfor _ in range(21):\n    capture_screenshot()\nprint(first)"

    result, _, _ = run_exec(True, code=code)

    assert os.path.isfile(result["screenshot_path"])
    assert len(_captures(_shot_folder())) == 22


def test_files_saved_by_explicit_path_survive_the_trim(run_exec):
    images, staging = _images(), _staging()
    for folder in (_shot_folder(), staging):
        folder.mkdir(parents=True, exist_ok=True)
    mine = [images / f"browser_exec_{'ab' * 16}.png", staging / "notes.png"]
    for path in mine:
        path.write_bytes(b"png")
        _age(path)

    run_exec(True, code="for _ in range(21):\n    capture_screenshot()")
    run_exec(True, code="print('no capture')")

    assert all(path.exists() for path in mine)


@pytest.mark.parametrize("dirname", ["home with spaces", "home ü"])
@pytest.mark.parametrize("show", ["print(capture_screenshot())", "print(repr(capture_screenshot()))",
                                  "import json\nprint(json.dumps({{'shot': capture_screenshot()}}))",
                                  "import json\nprint(json.dumps([capture_screenshot()], ensure_ascii=False))"],
                         ids=["plain", "repr", "json", "json-utf8"])
def test_a_capture_is_found_however_it_is_printed(run_exec, monkeypatch, tmp_path, dirname, show):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / dirname))

    result, _, _ = run_exec(True, code=show)

    assert os.path.dirname(result["screenshot_path"]) == str(_shot_folder())


@pytest.mark.parametrize("after", ["", ".", "!", "?", ",next", "|", ".bak", "\\n/other/b.txt"])
@pytest.mark.parametrize("saved", [True, False], ids=["no-path", "explicit"])
def test_text_right_after_a_printed_path_does_not_hide_it(tmp_path, after, saved):
    shot = tmp_path / "a.png"
    shot.write_bytes(b"png")

    assert bu_cli._find_screenshot(f"saved {shot}{after}", 0, [str(shot)] if saved else []) == str(shot)


@pytest.mark.parametrize("suffix", ["", "-annotated.png", ".redacted.png", ".-redacted.PNG"],
                         ids=["same-name-elsewhere", "longer-name", "dotted-name", "dot-dash-name"])
def test_a_printed_copy_is_never_taken_for_the_capture(run_exec, monkeypatch, tmp_path, suffix):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home with spaces"))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    target = f"shot + {suffix!r}" if suffix else repr(str(elsewhere))
    code = f"import shutil\nshot = capture_screenshot()\nprint(shutil.copy(shot, {target}))"

    result, _, _ = run_exec(True, code=code)

    originals = [p for p in _shot_folder().iterdir() if re.fullmatch(r"browser_exec_[0-9a-f]{32}\.png", p.name)]
    assert len(originals) == 1
    assert result.get("screenshot_path") != str(originals[0])
    assert "agent_visible_screenshot_path" not in result


def test_a_linked_capture_folder_is_never_written_or_trimmed(run_exec, tmp_path):
    elsewhere = tmp_path / "someone-elses"
    elsewhere.mkdir()
    theirs = []
    for i in range(24):
        path = elsewhere / f"browser_exec_{i:032x}.png"
        path.write_bytes(b"png")
        _age(path)
        theirs.append(path)
    elsewhere.chmod(0o755)
    mode = stat.S_IMODE(elsewhere.stat().st_mode)
    _images().mkdir(parents=True, exist_ok=True)
    _shot_folder().symlink_to(elsewhere, target_is_directory=True)

    result, _, _ = run_exec(True, code="print(capture_screenshot())")

    assert result.get("success") is True, result.get("stderr") or result
    assert all(path.exists() for path in theirs) and len(list(elsewhere.iterdir())) == 24
    assert stat.S_IMODE(elsewhere.stat().st_mode) == mode  # the link's target is not chmodded either


def test_a_capture_reaches_the_cache_on_a_python_without_isjunction(run_exec, monkeypatch):
    monkeypatch.delattr(os.path, "isjunction", raising=False)  # as on Python 3.11

    result, _, _ = run_exec(True, code="print(capture_screenshot())")

    assert result.get("success") is True, result.get("stderr") or result
    assert Path(result["screenshot_path"]).parent == _shot_folder()


def test_a_remote_terminal_gets_the_capture_at_its_own_path(run_exec, monkeypatch):
    synced = []
    env = SimpleNamespace(_remote_home="/home/remote",
                          _sync_manager=SimpleNamespace(sync=lambda force=False: synced.append(force)))
    monkeypatch.setattr(bu_cli, "get_active_env", lambda task_id, **kw: env, raising=False)

    result, _, _ = run_exec(True, code="print(capture_screenshot())")

    name = os.path.basename(result["screenshot_path"])
    assert result.get("agent_visible_screenshot_path") == f"/home/remote/.hermes/cache/images/browser_exec/{name}"
    assert synced == [True]


@pytest.mark.parametrize("started, setting", [(True, "false"), (False, "false"), (False, "on")],
                         ids=["live", "not-started", "not-a-yes-to-the-backend"])
def test_an_ssh_terminal_without_file_sync_gets_no_terminal_path(run_exec, monkeypatch, started, setting):
    env = SimpleNamespace(_remote_home="/home/remote", _sync_manager=None) if started else None
    monkeypatch.setattr(bu_cli, "get_active_env", lambda task_id, **kw: env, raising=False)
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_SSH_SYNC_FILES", setting)

    result, _, _ = run_exec(True, code="print(capture_screenshot())")

    assert os.path.isfile(result["screenshot_path"]) and "agent_visible_screenshot_path" not in result


def test_an_ssh_terminal_not_started_yet_gets_the_path_its_first_sync_fills(run_exec, monkeypatch):
    monkeypatch.setattr(bu_cli, "get_active_env", lambda task_id, **kw: None, raising=False)
    monkeypatch.setenv("TERMINAL_ENV", "ssh")

    result, _, _ = run_exec(True, code="print(capture_screenshot())")

    name = os.path.basename(result["screenshot_path"])
    assert result.get("agent_visible_screenshot_path") == f"~/.hermes/cache/images/browser_exec/{name}"


@pytest.mark.parametrize("show", [json.dumps, repr], ids=["json", "repr"])
def test_a_windows_capture_is_reported_as_saved_not_as_printed(monkeypatch, show):
    saved = rf"C:\Users\me\.hermes\cache\images\browser_exec\browser_exec_{'a' * 32}.png"
    # Windows opens either spelling
    monkeypatch.setattr(os.path, "isfile", lambda p: p.replace("\\\\", "\\") == saved)
    monkeypatch.setattr(os.path, "getmtime", lambda p: 100.0)

    assert bu_cli._find_screenshot(show(saved), 100.0, [saved]) == saved


def test_an_explicit_path_in_the_image_cache_gets_no_terminal_path(run_exec, monkeypatch):
    env = SimpleNamespace(_remote_home="/home/remote", _sync_manager=None)
    monkeypatch.setattr(bu_cli, "get_active_env", lambda task_id, **kw: env, raising=False)
    target = _shot_folder() / f"browser_exec_{'cd' * 16}.png"  # named like a no-path capture
    target.parent.mkdir(parents=True, exist_ok=True)

    result, _, _ = run_exec(True, code=f"print(capture_screenshot({str(target)!r}))")

    assert result["screenshot_path"] == str(target)
    assert "agent_visible_screenshot_path" not in result


def test_an_unreadable_terminal_policy_drops_only_the_terminal_path(run_exec, monkeypatch):
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable

    def refuse(path, env, task_id=None):
        raise TerminalPolicyUnavailable("cannot read the routed profile's config")
    monkeypatch.setattr(bu_cli, "agent_visible_cache_artifact", refuse, raising=False)

    result, _, _ = run_exec(True, code="print(capture_screenshot())")

    assert os.path.isfile(result["screenshot_path"]) and "agent_visible_screenshot_path" not in result


def test_each_profile_syncs_only_its_own_terminal(run_exec, monkeypatch, tmp_path):
    """A -> B -> A on one process: B has no terminal yet, and the raw task id holds a decoy env."""
    from gateway.run import _profile_runtime_scope
    import tools.terminal_tool as tt

    a = tmp_path / "a-home"
    b = a / "profiles" / "b"
    b.mkdir(parents=True)
    for home, backend in ((a, "ssh"), (b, "docker")):
        (home / "config.yaml").write_text(f"terminal:\n  backend: {backend}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(a))
    synced = {"a": 0, "decoy": 0}

    def env_for(name, home):
        def sync(force=False):
            synced[name] += 1
        return SimpleNamespace(_remote_home=home, _sync_manager=SimpleNamespace(sync=sync))
    with _profile_runtime_scope(a):
        a_key = tt._resolve_container_task_id("t")
    assert a_key != "t"  # the routed key differs, so the raw one can hold the decoy
    monkeypatch.setitem(tt._active_environments, a_key, env_for("a", "/home/a"))
    monkeypatch.setitem(tt._active_environments, "t", env_for("decoy", "/home/decoy"))

    hints = []
    for home in (a, b, a):
        with _profile_runtime_scope(home):
            result, _, _ = run_exec(True, code="print(capture_screenshot())")
        hints.append(result.get("agent_visible_screenshot_path", ""))

    assert hints[0].startswith("/home/a/.hermes/cache/images/browser_exec/")
    assert hints[1].startswith("/root/.hermes/cache/images/browser_exec/")
    assert hints[2].startswith("/home/a/.hermes/cache/images/browser_exec/")
    assert synced == {"a": 2, "decoy": 0}


def test_a_failed_capture_leaves_nothing_behind(run_exec, monkeypatch):
    monkeypatch.setenv("FAKE_SHOT_JUNK", "1")

    result, _, _ = run_exec(True, code="print(capture_screenshot(max_dim=100))")

    assert result.get("success") is False
    staging = _staging()
    assert _captures(_shot_folder()) == [] and (not staging.exists() or list(staging.iterdir()) == [])


@pytest.mark.parametrize("err", [errno.EXDEV, errno.EACCES], ids=["other-filesystem", "unwritable"])
def test_a_failed_rename_falls_back_to_the_harness_temp_dir(monkeypatch, tmp_path, err):
    from tools import browser_use_shot

    shots, staging = tmp_path / "images", tmp_path / "staging"
    shots.mkdir()
    staging.mkdir()
    fallback = tmp_path / "harness" / "shot.png"
    fallback.parent.mkdir()
    monkeypatch.setattr(browser_use_shot, "_default_shot_path", lambda: str(fallback))

    def refuse(src, dst):
        raise OSError(err, os.strerror(err))
    monkeypatch.setattr(browser_use_shot.os, "replace", refuse)
    data = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
    capture = browser_use_shot.make_capture_screenshot(lambda *a, **k: {"data": data}, dict, shot_dir=str(shots),
                                                       shot_log=str(staging / "list.log"))

    assert capture() == str(fallback) and fallback.is_file()
    assert list(shots.iterdir()) == [] and list(staging.iterdir()) == []
