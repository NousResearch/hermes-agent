"""Raw CDP evaluation must not bypass the browser SSRF guard by assembling its target at runtime.

``expression_targets_private_url`` only sees URL literals, so ``fetch(String.fromCharCode(...))`` passes
the pre-scan and reaches any address the browser can. While the private-address guard is active,
``browser_cdp`` runs the CDP evaluation methods with V8's ``throwOnSideEffect`` and refuses the script
entry points that cannot honor a per-evaluation fence — on the stateless ``target_id`` route and the
supervisor ``frame_id`` route alike (#127886).
"""

import json
import shutil
import subprocess

import pytest

from tools import browser_cdp_tool, browser_url_policy

EVALUATE_METHODS = ("Runtime.evaluate", "Runtime.callFunctionOn", "Debugger.evaluateOnCallFrame")
UNBOUNDED_METHODS = ("Page.addScriptToEvaluateOnNewDocument", "Runtime.runScript", "Debugger.setScriptSource")
# The bypass shape: no URL literal for the pre-scan, a private target assembled at runtime.
ASSEMBLED_PRIVATE_FETCH = "fetch(String.fromCharCode(104,116,116,112,58,47,47)+'169.254.169.254')"
PROGRAM = "var total=0; if (true) total=3; total"


@pytest.fixture
def guard_on(monkeypatch):
    """Private-address guard active with a public page open: only the read-only policy is under test.
    The URL probes are stubbed so no hostname is ever resolved."""
    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)
    monkeypatch.setattr(browser_url_policy, "url_blocked", lambda url: False)
    monkeypatch.setattr(browser_url_policy, "literal_targets_metadata", lambda url: False)
    monkeypatch.setattr(browser_cdp_tool, "_current_page_private_url", lambda endpoint, target_id: None)


@pytest.fixture
def transports(monkeypatch):
    """Both dispatch routes faked: every call the tool would send lands in the list as
    ``(route, method, params)``."""
    sent = []
    monkeypatch.setattr(browser_cdp_tool, "_resolve_cdp_endpoint",
                        lambda: "ws://127.0.0.1:9222/devtools/browser/mock")

    async def fake_call(ws_url, method, params, target_id, timeout):
        sent.append(("stateless", method, params))
        return {"result": {"value": 3}}

    def fake_supervisor_route(**kwargs):
        sent.append(("frame_id", kwargs["method"], kwargs["params"]))
        return json.dumps({"success": True, "method": kwargs["method"], "result": {"value": 3}})

    monkeypatch.setattr(browser_cdp_tool, "_cdp_call", fake_call)
    monkeypatch.setattr(browser_cdp_tool, "_browser_cdp_via_supervisor", fake_supervisor_route)
    return sent


def _call(route, method, params):
    if route == "frame_id":
        return json.loads(browser_cdp_tool.browser_cdp(method=method, params=params, frame_id="frame-1",
                                                       task_id="task-1"))
    return json.loads(browser_cdp_tool.browser_cdp(method=method, params=params, target_id="T", task_id="task-1"))


BOTH_ROUTES = pytest.mark.parametrize("route", ["stateless", "frame_id"])


class TestGuardPolicy:
    @pytest.mark.parametrize("method", EVALUATE_METHODS)
    def test_evaluation_runs_read_only_with_program_text_unchanged(self, guard_on, method):
        params = {"expression": PROGRAM, "returnByValue": True, "userGesture": True}
        guarded = browser_url_policy.guard_runtime_evaluate(method, params)
        assert guarded["throwOnSideEffect"] is True
        assert guarded["expression"] == PROGRAM
        assert guarded["returnByValue"] is True and guarded["userGesture"] is True
        if method == "Debugger.evaluateOnCallFrame":
            assert "awaitPromise" not in guarded  # the method has no such parameter
        else:
            assert guarded["awaitPromise"] is False
        assert "throwOnSideEffect" not in params  # the caller's dict is never mutated

    def test_async_execution_is_refused(self, guard_on):
        for method in EVALUATE_METHODS:
            with pytest.raises(ValueError, match="read-only"):
                browser_url_policy.guard_runtime_evaluate(method, {"awaitPromise": True})
        with pytest.raises(ValueError, match="read-only"):
            browser_url_policy.guard_runtime_evaluate("Runtime.evaluate", {"expression": "1", "replMode": True})

    @pytest.mark.parametrize("method", UNBOUNDED_METHODS)
    def test_unbounded_script_entry_points_are_refused(self, guard_on, method):
        with pytest.raises(ValueError, match=method):
            browser_url_policy.guard_runtime_evaluate(method, {"source": "window.__probe = 1"})

    def test_other_methods_are_untouched_under_the_guard(self, guard_on):
        for method in ("Page.navigate", "Network.getAllCookies", "Target.getTargets", "Input.insertText"):
            params = {"text": "hello", "url": "about:blank"}
            assert browser_url_policy.guard_runtime_evaluate(method, params) is params

    def test_guard_off_leaves_every_request_untouched(self, monkeypatch):
        monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: False)
        for method in (*EVALUATE_METHODS, *UNBOUNDED_METHODS):
            params = {"expression": PROGRAM, "awaitPromise": True}
            assert browser_url_policy.guard_runtime_evaluate(method, params) is params


@BOTH_ROUTES
@pytest.mark.parametrize("method", EVALUATE_METHODS)
def test_both_routes_dispatch_read_only_params(guard_on, transports, route, method):
    params = {"expression": PROGRAM, "functionDeclaration": "function(){return 3}", "returnByValue": True}
    result = _call(route, method, params)
    assert result["success"] is True, result
    assert [entry[:2] for entry in transports] == [(route, method)]
    sent = transports[0][2]
    assert sent["throwOnSideEffect"] is True
    assert sent.get("awaitPromise", False) is False
    assert sent["expression"] == PROGRAM
    assert sent["functionDeclaration"] == "function(){return 3}"
    assert "throwOnSideEffect" not in params


@BOTH_ROUTES
@pytest.mark.parametrize("method,params,reason", [
    *[(m, {"source": "window.__probe = 1"}, "cannot enforce guarded read-only") for m in UNBOUNDED_METHODS],
    ("Runtime.evaluate", {"expression": ASSEMBLED_PRIVATE_FETCH, "awaitPromise": True}, "read-only"),
    ("Runtime.evaluate", {"expression": "1", "replMode": True}, "read-only"),
    ("Runtime.callFunctionOn", {"functionDeclaration": "async function(){await 1}", "awaitPromise": True}, "read-only"),
])
def test_refused_requests_never_reach_the_transport(guard_on, transports, route, method, params, reason):
    result = _call(route, method, params)
    assert "error" in result, result
    assert "Blocked:" in result["error"] and reason in result["error"], result
    assert result["method"] == method
    assert transports == []


@BOTH_ROUTES
def test_private_literal_is_still_refused_before_the_read_only_fence(guard_on, transports, route, monkeypatch):
    """The pre-screen keeps its own verdict: a private URL literal never reaches the engine, fence or not."""
    monkeypatch.setattr(browser_url_policy, "url_blocked", lambda url: "10.0.0.1" in url)
    result = _call(route, "Runtime.evaluate", {"expression": "fetch('http://10.0.0.1/secret')"})
    assert "private or internal address" in result["error"]
    assert transports == []


@BOTH_ROUTES
def test_guard_off_sends_the_original_params(monkeypatch, transports, route):
    """A local session (or ``allow_private_urls``) keeps raw CDP as it was: no fence, async allowed."""
    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: False)
    async_eval = {"expression": ASSEMBLED_PRIVATE_FETCH, "awaitPromise": True}
    assert _call(route, "Runtime.evaluate", async_eval)["success"] is True
    assert transports[-1][0] == route and transports[-1][2] == async_eval
    injected = {"source": "window.__probe = 1"}
    assert _call(route, "Page.addScriptToEvaluateOnNewDocument", injected)["success"] is True
    assert transports[-1][0] == route and transports[-1][2] == injected


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_real_v8_rejects_deferred_work_and_preserves_globals(guard_on):
    """The fence is the engine's, on real V8: inspection programs evaluate, assembled/deferred network
    calls and global mutations are rejected before running, and the page's own fetch still works."""
    params = browser_url_policy.guard_runtime_evaluate("Runtime.evaluate", {"returnByValue": True})
    script = r'''
const assert = require('node:assert/strict');
const inspector = require('node:inspector');
const s = new inspector.Session(); s.connect();
const post = (m,p) => new Promise((resolve,reject)=>s.post(m,p,(e,r)=>e?reject(e):resolve(r)));
(async()=>{
 const originalFetch = globalThis.fetch;
 const params = JSON.parse(process.argv[1]);
 const good = ['1+2', 'if(true){3}', '(()=>{var n=0;for(var i=0;i<3;i++)n+=i;return n})()',
               '(function(){function answer(){return 3}return answer()})()'];
 for(const expression of good){const r=await post('Runtime.evaluate',{...params,expression});
   assert.equal(r.exceptionDetails,undefined); assert.equal(r.result.value,3);}
 const bad = ["fetch(String.fromCharCode(104,116,116,112,58,47,47)+'169.254.169.254')",
  "setTimeout(()=>fetch('http://127.0.0.1'),0)",
  "queueMicrotask(()=>fetch('http://127.0.0.1'))",
  "Promise.resolve().then(()=>fetch('http://127.0.0.1'))",
  "(async()=>{await Promise.resolve();fetch('http://127.0.0.1')})()",
  "globalThis.fetch=()=>3", "var total=0;total", "function answer(){return 3};answer()"];
 for(const expression of bad){const r=await post('Runtime.evaluate',{...params,expression});
  assert.match(r.exceptionDetails.exception.description,/Possible side-effect/);}
 assert.equal(globalThis.fetch,originalFetch);
 const pageFetch=await fetch('data:text/plain,page-works'); assert.equal(await pageFetch.text(),'page-works');
 s.disconnect(); console.log(JSON.stringify({good:good.length,blocked:bad.length,pageFetch:'page-works'}));
})().catch(e=>{console.error(e);process.exitCode=1});
'''
    result = subprocess.run([shutil.which("node"), "-e", script, json.dumps(params)],
                            capture_output=True, text=True, timeout=20, check=True)
    assert json.loads(result.stdout) == {"good": 4, "blocked": 8, "pageFetch": "page-works"}
