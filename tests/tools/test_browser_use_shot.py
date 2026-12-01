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
from browser import session as bs
from browser import session_cloud as bs_cloud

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
        if method == "Page.captureScreenshot":
            if params.get("format") == "png" and state["hidden"]:
                raise h._IPCResponseTimeout(f"{method} timed out after {_response_timeout:g}s")
            return {"data": image(params["format"])}
        raise AssertionError(method)

    h.cdp = cdp
    h._send = lambda req: {}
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
            autospawn_daemon_kind: str = ""):
        monkeypatch.setattr(bs_cloud, "get_cloud_provider", (lambda: object()) if cloud else (lambda: None))
        if autospawn_daemon_kind:  # direct-API Browser Use config: the harness picks its own browser
            monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: SimpleNamespace(name="browser-use"))
            monkeypatch.setattr(bu_cli, "_use_gateway", lambda cfg: False)
            monkeypatch.setattr(bu_cli, "_browser_use_api_key_set", lambda: True)
        monkeypatch.setenv("FAKE_DAEMON_KIND", autospawn_daemon_kind)
        monkeypatch.setattr(bs, "get_session_info",
                            lambda key: {"cdp_url": f"ws://127.0.0.1:47000/devtools/browser/{key}",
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


def test_js_call_passes_python_values_as_json_literals(run_exec):
    # Quotes, an apostrophe, a newline and a backslash: each would break JS spliced into the source by hand.
    code = 'print(js_call("(s, t) => [s, t];", "#q", "d\'água\\n\\\\ \\"x\\""))'
    result, _, calls = run_exec(True, code=code)

    assert result.get("success") is True, result.get("stderr") or result
    evals = [c["expression"] for c in calls if c["method"] == "Runtime.evaluate"]
    assert evals == ['((s, t) => [s, t])("#q", ' + json.dumps("d'água\n\\ \"x\"") + ")"], evals


def test_js_call_keeps_one_the_agent_workspace_already_defines():
    from tools import browser_use_shot

    own = lambda *a, **k: "mine"
    helpers = SimpleNamespace(js_call=own, js=lambda e, target_id=None: e, cdp=None, current_tab=None,
                              capture_screenshot=None, new_tab=None)
    browser_use_shot.install(helpers)
    assert helpers.js_call is own

    del helpers.js_call
    browser_use_shot.install(helpers)
    assert helpers.js_call("(a) => a", [1, "x"], target_id=None) == '((a) => a)([1, "x"])'
    with pytest.raises(TypeError):
        helpers.js_call("  ")


def test_browser_and_page_aliases_exist_in_the_real_harness_namespace(run_exec):
    # Models trained on Playwright/Selenium write browser.goto(...) / page.evaluate(...): seen live on TARS as
    # "NameError: name 'browser' is not defined".
    code = ('print(type(browser).__name__, page is browser, driver is browser)\n'
            'print(page.evaluate("(s) => s", "#q"))')
    result, _, calls = run_exec(True, code=code)

    assert result.get("success") is True, result.get("stderr") or result
    assert "BrowserFacade True True" in result["output"], result
    evals = [c["expression"] for c in calls if c["method"] == "Runtime.evaluate"]
    assert evals == ['((s) => s)("#q")'], evals


def test_traceback_quotes_the_agents_own_line_not_the_launchers(run_exec):
    result, _, _ = run_exec(True, code="x = 1\ny = 2\nprint(valor_de_outra_chamada)\n")

    assert result.get("success") is False
    stderr = result.get("stderr", "")
    assert 'line 3, in <module>\n    print(valor_de_outra_chamada)' in stderr, stderr
    assert "importlib" not in stderr.split("<module>")[-1], stderr
    assert "do NOT survive between browser_exec calls" in result.get("hint", ""), result


class _FakeHelpers(SimpleNamespace):
    """The helpers module as the facade sees it; every call is logged."""

    def __init__(self, tab_url="https://example.com/", js_value=None):
        log = []
        rec = lambda name, ret=None: (lambda *a, **k: (log.append((name, a, k)), ret)[1])
        super().__init__(
            log=log, current_tab=lambda: {"targetId": "T1", "url": tab_url}, new_tab=rec("new_tab", "T2"),
            goto_url=rec("goto_url"), wait_for_load=rec("wait_for_load", True),
            wait_for_network_idle=rec("wait_for_network_idle", True), page_info=rec("page_info", {"url": "u"}),
            js=rec("js", js_value), js_call=rec("js_call", js_value), cdp=rec("cdp", {"cookies": [{"name": "s"}]}),
            click_at_xy=rec("click_at_xy"), fill_input=rec("fill_input"), press_key=rec("press_key"),
            wait_for_element=rec("wait_for_element", False), capture_screenshot=rec("capture_screenshot", "/s.png"),
            wait=rec("wait"))


@pytest.mark.parametrize("tab_url, helper", [("https://example.com/", "goto_url"), ("chrome://newtab/", "new_tab")])
def test_facade_goto_navigates_and_waits(tab_url, helper):
    from tools.browser_use_shot import BrowserFacade

    h = _FakeHelpers(tab_url)
    assert BrowserFacade(h).goto("https://alvo.test/") == {"url": "u"}
    assert [c[0] for c in h.log] == [helper, "wait_for_load", "page_info"], h.log


def test_facade_playwright_and_selenium_spellings():
    from tools.browser_use_shot import BrowserFacade

    h = _FakeHelpers(js_value="Titulo")
    page = BrowserFacade(h)
    assert page.title() == "Titulo" and page.title == "Titulo"  # Playwright method and Selenium property
    page.evaluate("document.title")
    page.evaluate("el => el.id", "#x")
    page.fill("#q", 42)
    page.set_extra_http_headers({"X-Test": 1})
    assert page.cookies() == [{"name": "s"}]
    page.close()  # the session outlives the call: no CDP traffic
    assert [c[0] for c in h.log] == ["js", "js", "js", "js_call", "fill_input", "cdp", "cdp", "cdp"], h.log
    assert h.log[3][1] == ("el => el.id", "#x") and h.log[4][1] == ("#q", "42")
    assert h.log[6][1] == ("Network.setExtraHTTPHeaders",) and h.log[6][2] == {"headers": {"X-Test": "1"}}
    with pytest.raises(TimeoutError):
        page.wait_for_selector("#nunca", timeout=500)
    assert h.log[-1] == ("wait_for_element", ("#nunca",), {"timeout": 0.5, "visible": False})
    assert page.page_info() == {"url": "u"}  # any helper is reachable as an attribute
    with pytest.raises(AttributeError, match="Playwright-style aliases"):
        page.find_element("id", "q")


def test_facade_click_uses_a_real_mouse_click_and_reports_a_missing_element():
    from tools.browser_use_shot import BrowserFacade

    h = _FakeHelpers(js_value={"x": 10, "y": 20})
    BrowserFacade(h).click("#ok")
    assert h.log[-1] == ("click_at_xy", (10, 20), {})
    with pytest.raises(RuntimeError, match="element not found"):
        BrowserFacade(_FakeHelpers(js_value=None)).click("#nada")


def test_facade_names_never_replace_the_agents_own():
    from tools import browser_use_shot

    mine = object()
    helpers = SimpleNamespace(browser=mine, js=lambda e, target_id=None: e, cdp=None, current_tab=None,
                              capture_screenshot=None, new_tab=None)
    browser_use_shot.install(helpers)
    assert helpers.browser is mine
    assert isinstance(helpers.page, browser_use_shot.BrowserFacade) and helpers.page is helpers.driver


def test_hermes_tools_imports_work_inside_browser_exec(run_exec, tmp_path):
    # Seen live on TARS: an execute_code-style script in browser_exec died with
    # "ModuleNotFoundError: No module named 'hermes_tools'".
    target = tmp_path / "ws" / "a.txt"
    code = (f"from hermes_tools import read_file, write_file, terminal, search_files, json_parse, page\n"
            f"print(write_file({str(target)!r}, 'um\\ndois\\n')['status'])\n"
            f"print(read_file({str(target)!r}, offset=2)['content'].strip())\n"
            f"print(terminal('echo oi; exit 3'))\n"
            f"print(len(search_files('dois', path={str(target.parent)!r})['matches']))\n"
            f"print(json_parse('[1]'), type(page).__name__)\n")
    result, _, _ = run_exec(True, code=code)

    assert result.get("success") is True, result.get("stderr") or result
    assert result["output"].splitlines() == ["ok", "dois", "{'output': 'oi\\n', 'exit_code': 3}", "1",
                                             "[1] BrowserFacade"], result["output"]


def test_hermes_tools_names_the_agent_side_tools_it_cannot_run(run_exec):
    result, _, _ = run_exec(True, code="from hermes_tools import web_search\n")

    assert result.get("success") is False
    assert "Call that tool directly outside browser_exec" in result.get("hint", ""), result


def test_hermes_tools_module_getattr_explains_what_to_use():
    from tools.browser_use_shot import make_hermes_tools_module

    mod = make_hermes_tools_module(SimpleNamespace(page_info=lambda: {"url": "u"}))
    assert mod.page_info() == {"url": "u"}
    with pytest.raises(AttributeError, match="http_get"):
        mod.web_extract
