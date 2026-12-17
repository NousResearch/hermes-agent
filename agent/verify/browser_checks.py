"""Browser acceptance checks for ``hermes verify``.

A project binds a route, a few steps and the expected result to its verify recipe
(``browserChecks`` in ``.hermes/environment.json``). After the app boots and answers
its readiness poll, each check opens the route in a real Chromium, runs its steps and
judges the rendered page. Every check ends in exactly one state:

* ``passed``  - the expected text/element is on the page;
* ``failed``  - the page rendered blank, or the expectation is missing;
* ``blocked`` - a sign-in page appeared that the check did not declare. The run stops
  there, before any further step, so nothing is typed or submitted: a person has to
  look at it;
* ``not_run`` - the app never came up (a failed phase, no start command, no browser).

The checks are authored by the project (the same trust level as its recipe
commands), never by page content.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from websockets.exceptions import WebSocketException

from tools.drive_preview_tool import VIEWPORT_PRESETS

PASSED, FAILED, BLOCKED, NOT_RUN = "passed", "failed", "blocked", "not_run"
_STEP_KINDS = ("goto", "click", "fill", "wait")
_DEFAULT_WAIT = 5.0
# What a browser launch or a DevTools round-trip can raise: no binary, a refused or closed socket,
# a timed-out reply, a protocol error, a malformed reply.
_BROWSER_ERRORS = (OSError, RuntimeError, TimeoutError, WebSocketException, ValueError, KeyError, IndexError)

# Read once per judgement: visible text, sign-in signals, whether anything paints.
_SNAPSHOT_JS = r"""(() => {
  const visible = (el) => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const pw = [...document.querySelectorAll('input[type=password]')].some(visible);
  const media = [...document.querySelectorAll('img,canvas,svg,video')].some(visible);
  const body = document.body;
  return JSON.stringify({ url: location.href, title: document.title,
    text: body ? body.innerText : '', password: pw, media: media });
})()"""


@dataclass
class BrowserCheck:
    """One project-authored acceptance check: open ``route``, run ``steps``, expect a result."""

    name: str
    route: str = "/"
    steps: list[dict[str, Any]] = field(default_factory=list)
    expect_text: list[str] = field(default_factory=list)
    expect_selector: str | None = None
    viewport: str | None = None
    allow_login: bool = False

    @classmethod
    def from_dict(cls, raw: Any) -> BrowserCheck | None:
        if not isinstance(raw, dict) or not isinstance(raw.get("name"), str) or not raw["name"].strip():
            return None
        route = raw.get("route") if isinstance(raw.get("route"), str) else "/"
        steps = [s for s in raw.get("steps") or [] if isinstance(s, dict) and any(k in s for k in _STEP_KINDS)]
        expect = raw.get("expect") if isinstance(raw.get("expect"), dict) else {}
        text = expect.get("text")
        texts = [text] if isinstance(text, str) else [t for t in text or [] if isinstance(t, str)]
        selector = expect.get("selector")
        viewport = raw.get("viewport")
        return cls(
            name=raw["name"].strip(), route=route if route.startswith("/") else "/" + route, steps=steps,
            expect_text=[t for t in texts if t.strip()],
            expect_selector=selector if isinstance(selector, str) and selector.strip() else None,
            viewport=viewport if isinstance(viewport, str) and viewport in VIEWPORT_PRESETS else None,
            allow_login=raw.get("allowLogin") is True,
        )

    def to_dict(self) -> dict[str, Any]:
        expect: dict[str, Any] = {}
        if self.expect_text:
            expect["text"] = list(self.expect_text)
        if self.expect_selector:
            expect["selector"] = self.expect_selector
        out: dict[str, Any] = {"name": self.name, "route": self.route, "steps": list(self.steps), "expect": expect}
        if self.viewport:
            out["viewport"] = self.viewport
        if self.allow_login:
            out["allowLogin"] = True
        return out


@dataclass
class BrowserCheckResult:
    name: str
    status: str
    reason: str
    url: str = ""
    screenshot: str | None = None
    steps_run: int = 0

    @property
    def ok(self) -> bool:
        return self.status == PASSED

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "reason": self.reason, "url": self.url,
                "screenshot": self.screenshot, "stepsRun": self.steps_run}


def parse_checks(raw: Any) -> list[BrowserCheck]:
    return [c for c in (BrowserCheck.from_dict(r) for r in raw or []) if c is not None]


def not_run(checks: list[BrowserCheck], reason: str) -> list[BrowserCheckResult]:
    return [BrowserCheckResult(c.name, NOT_RUN, reason) for c in checks]


def judge_page(snapshot: dict[str, Any], check: BrowserCheck, *, final: bool) -> tuple[str, str] | None:
    """The verdict a page snapshot forces, or ``None`` to keep going.

    A sign-in form the check did not declare blocks at once (before any further step);
    the content verdicts apply only to the final page."""
    if snapshot.get("password") and not check.allow_login:
        return BLOCKED, f"a sign-in page appeared at {snapshot.get('url') or 'the page'}; it needs you, nothing was typed or submitted"
    if not final:
        return None
    text = str(snapshot.get("text") or "")
    if not text.strip() and not snapshot.get("media"):
        return FAILED, "the page rendered blank (no visible text or media)"
    missing = [t for t in check.expect_text if t not in text]
    if missing:
        return FAILED, "expected text not on the page: " + ", ".join(repr(t) for t in missing)
    if check.expect_selector and not snapshot.get("selector_found"):
        return FAILED, f"expected element {check.expect_selector!r} not on the page"
    return PASSED, "expected result is on the page"


class Page(Protocol):
    def navigate(self, url: str) -> None: ...
    def evaluate(self, expression: str) -> Any: ...
    def set_viewport(self, width: int, height: int) -> None: ...
    def screenshot(self, path: Path) -> None: ...
    def close(self) -> None: ...


def _js_str(value: str) -> str:
    return json.dumps(value)


def _snapshot(page: Page, check: BrowserCheck) -> dict[str, Any]:
    snap = json.loads(page.evaluate(_SNAPSHOT_JS) or "{}")
    if check.expect_selector:
        snap["selector_found"] = bool(page.evaluate(f"!!document.querySelector({_js_str(check.expect_selector)})"))
    return snap


def _wait_for(page: Page, selector: str, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if page.evaluate(f"!!document.querySelector({_js_str(selector)})"):
            return True
        time.sleep(0.1)
    return False


def _run_step(page: Page, base_url: str, step: dict[str, Any]) -> str | None:
    """Run one step; return a failure reason, or ``None`` when it worked."""
    if "goto" in step:
        page.navigate(base_url + str(step["goto"]))
        return None
    selector = str(step.get("click") or step.get("fill") or step.get("wait") or "")
    if not _wait_for(page, selector, float(step.get("timeout") or _DEFAULT_WAIT)):
        return f"step could not find {selector!r}"
    if "click" in step:
        page.evaluate(f"document.querySelector({_js_str(selector)}).click()")
    elif "fill" in step:
        # A check never types into a password field, even one it declared.
        if page.evaluate(f"document.querySelector({_js_str(selector)}).type === 'password'"):
            return "refused to type into a password field"
        page.evaluate(
            f"(() => {{ const el = document.querySelector({_js_str(selector)}); el.focus();"
            f" el.value = {_js_str(str(step.get('value', '')))};"
            " el.dispatchEvent(new Event('input', {bubbles: true}));"
            " el.dispatchEvent(new Event('change', {bubbles: true})); })()"
        )
    return None


def run_check(page: Page, base_url: str, check: BrowserCheck, shot: Path | None) -> BrowserCheckResult:
    if check.viewport:
        page.set_viewport(*VIEWPORT_PRESETS[check.viewport])
    page.navigate(base_url + check.route)
    steps_run = 0
    verdict: tuple[str, str] | None = None
    snap: dict[str, Any] = {}
    pending = list(check.steps)
    while True:
        snap = _snapshot(page, check)
        verdict = judge_page(snap, check, final=not pending)
        if verdict is not None:
            break
        failure = _run_step(page, base_url, pending.pop(0))
        steps_run += 1
        if failure:
            verdict = (BLOCKED, f"{failure}; it needs you") if "password" in failure else (FAILED, failure)
            break
    status, reason = verdict or (FAILED, "no verdict")
    shot_path = None
    if shot is not None:
        try:
            page.screenshot(shot)
            shot_path = str(shot)
        except _BROWSER_ERRORS:
            shot_path = None
    return BrowserCheckResult(check.name, status, reason, str(snap.get("url") or ""), shot_path, steps_run)


def run_browser_checks(
    base_url: str, checks: list[BrowserCheck], *, shots_dir: Path | None = None,
    open_page: Callable[[], Page] | None = None,
) -> list[BrowserCheckResult]:
    """Run each check in a fresh page; a browser that cannot start reports ``not_run``."""
    if not checks:
        return []
    try:
        page = (open_page or launch_chromium)()
    except _BROWSER_ERRORS as exc:  # no browser on this host, a launch timeout
        return not_run(checks, f"no browser available: {exc}")
    results = []
    try:
        for i, check in enumerate(checks):
            shot = shots_dir / f"check-{i + 1}.png" if shots_dir is not None else None
            try:
                results.append(run_check(page, base_url.rstrip("/"), check, shot))
            except _BROWSER_ERRORS as exc:
                results.append(BrowserCheckResult(check.name, FAILED, f"browser error: {exc}"))
    finally:
        page.close()
    return results


# --- real Chromium over the DevTools protocol -------------------------------------------------


class _CdpPage:
    def __init__(self, key: str, ws_url: str):
        from websockets.sync.client import connect

        self._key, self._id = key, 0
        self._ws = connect(ws_url, max_size=None, open_timeout=10, ping_interval=None)
        self._call("Page.enable")

    def _call(self, method: str, params: dict[str, Any] | None = None, timeout: float = 15.0) -> dict[str, Any]:
        self._id += 1
        call_id = self._id
        self._ws.send(json.dumps({"id": call_id, "method": method, "params": params or {}}))
        deadline = time.monotonic() + timeout
        while True:
            msg = json.loads(self._ws.recv(timeout=max(0.1, deadline - time.monotonic())))
            if msg.get("id") == call_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error'].get('message')}")
                return msg.get("result") or {}

    def evaluate(self, expression: str) -> Any:
        res = self._call("Runtime.evaluate", {"expression": expression, "returnByValue": True})
        return (res.get("result") or {}).get("value")

    def navigate(self, url: str) -> None:
        self._call("Page.navigate", {"url": url})
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and self.evaluate("document.readyState") != "complete":
            time.sleep(0.1)
        time.sleep(0.3)  # let a client-side render settle

    def set_viewport(self, width: int, height: int) -> None:
        self._call("Emulation.setDeviceMetricsOverride",
                   {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": width < 600})

    def screenshot(self, path: Path) -> None:
        data = self._call("Page.captureScreenshot", {"format": "png"})["data"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(data))

    def close(self) -> None:
        from browser.launcher import stop_browser

        try:
            self._ws.close()
        finally:
            stop_browser(self._key)


def launch_chromium() -> Page:
    """A throwaway Chromium from the same launcher ``browser_exec`` uses: its configured binary
    (``browser.executable_path``), sandbox handling and ``browser.headed`` (watch it run)."""
    from browser.launcher import launch_chromium as launch, stop_browser

    key = f"verify-browser-checks-{os.getpid()}"
    browser, error = launch(key, timeout=30)
    if browser is None:
        raise RuntimeError(error or "the browser did not start")
    try:
        with urllib.request.urlopen(browser.http_url.rstrip("/") + "/json/list", timeout=5) as resp:
            pages = [t for t in json.loads(resp.read()) if t.get("type") == "page"]
        return _CdpPage(key, pages[0]["webSocketDebuggerUrl"])
    except BaseException:
        stop_browser(key)  # never leave the throwaway browser running
        raise
