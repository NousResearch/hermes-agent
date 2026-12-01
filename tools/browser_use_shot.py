"""Screenshot and tab helpers that browser_exec installs over browser-harness's own.

Chrome draws no compositor frame for a hidden tab, and some remotes (Browser Use cloud) never answer
``Page.captureScreenshot`` with ``format: "png"`` for one, so the harness's ``capture_screenshot()`` hangs
for its full 60 s IPC timeout. Its ``new_tab()`` and its daemon both create tabs with ``background=True``,
so the tab the agent drives is often hidden. browser_harness is a pinned third-party dependency; this
module is loaded by file path inside the harness process (``harness_command()``), so it imports nothing
from Hermes and touches the harness only through the helpers module it is given.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import tempfile
from typing import Any, Callable

# A png that has not arrived by then will not: a visible tab answers in well under a second, a hidden
# one on Browser Use cloud never does. jpeg on the same hidden tab answers in a few seconds.
PNG_DEADLINE_S = 10.0
JPEG_DEADLINE_S = 60.0
_HARNESS_MODULE = "browser_harness.helpers"
_log = logging.getLogger("hermes_browser_use_shot")


def _default_shot_path() -> str:
    try:
        from browser_harness import _ipc  # the harness's own per-user temp dir
        return str(_ipc._TMP / "shot.png")
    except (ImportError, AttributeError):
        return os.path.join(tempfile.gettempdir(), "shot.png")


def _bring_to_front_if_hidden(cdp: Callable[..., Any], current_tab: Callable[[], dict]) -> None:
    """Activate the attached tab when the page reports it is hidden. A visible tab is left alone, so a
    capture never takes window focus it does not need."""
    try:
        state = cdp("Runtime.evaluate", expression="document.visibilityState", returnByValue=True)
        if (state.get("result") or {}).get("value") != "hidden":
            return
        cdp("Target.activateTarget", targetId=current_tab()["targetId"])
    # A CDP error (Lightpanda has no Target.activateTarget) or a slow IPC round trip: capture anyway.
    except (RuntimeError, OSError, KeyError):
        return


def _write_shot(data: bytes, path: str, fmt: str) -> None:
    """Write ``data`` (encoded as ``fmt``) to ``path``, re-encoding a jpeg as png when the path says png:
    callers and the screenshot embed trust the extension."""
    if fmt == "jpeg" and path.lower().endswith(".png"):
        from PIL import Image
        Image.open(io.BytesIO(data)).save(path, format="PNG")
        return
    with open(path, "wb") as f:
        f.write(data)


def make_capture_screenshot(cdp: Callable[..., Any], current_tab: Callable[[], dict],
                            activate_hidden: Callable[[], bool] = lambda: False) -> Callable[..., str]:
    """``activate_hidden()`` is true only on a browser no human watches (cloud): on the user's own or
    connected Chrome, activating the agent's tab would switch the tab they are looking at. Every backend
    keeps the bounded png attempt and the jpeg fallback."""
    def capture_screenshot(path=None, full=False, max_dim=None):
        """Save a PNG of the current viewport. Set max_dim=1800 on a 2x display to keep the file under
        the 2000px-per-side limit some image-aware LLMs enforce."""
        path = os.fspath(path or _default_shot_path())  # a pathlib.Path works too
        if activate_hidden():
            _bring_to_front_if_hidden(cdp, current_tab)
        fmt = "png"
        try:
            r = cdp("Page.captureScreenshot", _response_timeout=PNG_DEADLINE_S,
                    format="png", captureBeyondViewport=full)
        except TimeoutError:
            fmt = "jpeg"
            try:
                r = cdp("Page.captureScreenshot", _response_timeout=JPEG_DEADLINE_S,
                        format="jpeg", quality=90, captureBeyondViewport=full)
            except TimeoutError as e:
                raise RuntimeError(
                    f"Page.captureScreenshot timed out (png after {PNG_DEADLINE_S:g}s, "
                    f"jpeg after {JPEG_DEADLINE_S:g}s)") from e
        _write_shot(base64.b64decode(r["data"]), path, fmt)
        if max_dim:
            from PIL import Image
            img = Image.open(path)
            if max(img.size) > max_dim:
                img.thumbnail((max_dim, max_dim))
                img.save(path)
        return path
    return capture_screenshot


def make_new_tab(new_tab: Callable[..., Any], cdp: Callable[..., Any],
                 activate: Callable[[], bool] = lambda: True) -> Callable[..., Any]:
    def new_tab_in_front(url="about:blank"):
        """Open (or reuse a blank) tab, navigate to url, and bring it to the front on a cloud browser."""
        tid = new_tab(url)
        if tid and activate():
            try:
                cdp("Target.activateTarget", targetId=tid)
            # The tab exists either way; a provider that rejects activation leaves it in the background.
            except (RuntimeError, OSError) as e:
                _log.warning("new_tab: Target.activateTarget failed, tab left in background: %s", e)
        return tid
    return new_tab_in_front


def make_js_call(js: Callable[..., Any]) -> Callable[..., Any]:
    def js_call(fn, *args, target_id=None):
        """Call the JS function expression ``fn`` with Python values as its arguments, and return its value.
        Each argument crosses as a JSON literal, so quotes, apostrophes, newlines and backslashes in page
        text or selectors never have to be escaped by hand:
        js_call("(sel, text) => { document.querySelector(sel).value = text }", "#q", "d'água\\nline 2")."""
        if not isinstance(fn, str) or not fn.strip():
            raise TypeError("js_call(fn, *args): fn must be a JS function expression string, "
                            "e.g. js_call('(sel) => document.querySelector(sel).innerText', '#main')")
        arg_list = ", ".join(json.dumps(a) for a in args)
        return js(f"({fn.strip().rstrip(';').rstrip()})({arg_list})", target_id=target_id)
    return js_call


class _CallableStr(str):
    """A str that also answers a call with itself: ``page.title`` (Selenium) and ``page.title()``
    (Playwright) both work."""
    def __call__(self) -> str:
        return str(self)


# A JS function expression (``function``, ``async``, ``(a, b) =>``, ``x =>``), not a plain expression.
_JS_FUNCTION_RE = re.compile(r"^(?:async\s+)?(?:function\b|\([^()]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>)")
_INTERNAL_URL_PREFIXES = ("chrome://", "chrome-untrusted://", "devtools://", "edge://", "chrome-extension://")
_ELEMENT_INFO_JS = r"""(sel) => Array.from(document.querySelectorAll(sel)).map((e, i) => ({
  index: i, tag: e.tagName.toLowerCase(), id: e.id || null, name: e.getAttribute('name'),
  type: e.getAttribute('type'), href: e.href || e.getAttribute('href'), src: e.src || null,
  value: ('value' in e) ? e.value : null, text: (e.innerText || e.textContent || '').trim().slice(0, 500)}))"""
_CLICK_TARGET_JS = r"""(sel) => { const e = document.querySelector(sel); if (!e) return null;
  e.scrollIntoView({block: 'center', inline: 'center'}); const r = e.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) { e.click(); return {clicked: true}; }
  return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }"""


class BrowserFacade:
    """``browser`` / ``page``: Playwright/Selenium-style names over the browser-harness helpers, synchronous
    (no ``await``). Models trained on those libraries reach for ``browser.goto(...)`` or ``page.click(...)``;
    without these names the call dies with ``NameError: name 'browser' is not defined``. Every method looks the
    helper up on the helpers module at call time, so Hermes' overrides and the agent's agent_helpers.py apply.
    Any other helper is reachable as an attribute too (``browser.page_info()``, ``browser.cdp(...)``)."""

    def __init__(self, helpers: Any):
        object.__setattr__(self, "_h", helpers)

    def _call(self, name: str, *args, **kwargs):
        return getattr(self._h, name)(*args, **kwargs)

    # --- navigation ---
    def goto(self, url: str, wait_until: Any = "load", timeout: Any = None, **_ignored) -> dict:
        """Navigate the attached tab (a fresh tab when it is a browser-internal page) and wait for load."""
        try:
            cur = (self._call("current_tab") or {}).get("url") or ""
        except Exception:
            cur = ""
        if cur.startswith(_INTERNAL_URL_PREFIXES):
            self._call("new_tab", url)
        else:
            self._call("goto_url", url)
        if wait_until not in (None, False, "commit"):
            self.wait_for_load_state(wait_until, timeout=timeout)
        return self._call("page_info")

    navigate = open = visit = get = goto

    def reload(self, **kwargs) -> dict:
        self._call("cdp", "Page.reload")
        self.wait_for_load_state(kwargs.get("wait_until", "load"), timeout=kwargs.get("timeout"))
        return self._call("page_info")

    def go_back(self, **_ignored) -> None:
        self._call("js", "history.back()")
        self._call("wait_for_load")

    def go_forward(self, **_ignored) -> None:
        self._call("js", "history.forward()")
        self._call("wait_for_load")

    back, forward, refresh = go_back, go_forward, reload

    # --- page state ---
    @property
    def url(self) -> _CallableStr:
        return _CallableStr(self._call("js", "location.href") or "")

    current_url = url

    @property
    def title(self) -> _CallableStr:
        return _CallableStr(self._call("js", "document.title") or "")

    def content(self) -> str:
        return self._call("js", "document.documentElement.outerHTML") or ""

    @property
    def page_source(self) -> str:
        return self.content()

    def text(self) -> str:
        return self._call("js", "document.body ? document.body.innerText : ''") or ""

    # --- JS ---
    def evaluate(self, expression: str, *args):
        """Playwright ``page.evaluate``: a JS function expression gets ``args`` as JSON values; any other
        expression is evaluated as-is."""
        src = (expression or "").strip()
        if args or _JS_FUNCTION_RE.match(src):
            return self._call("js_call", src, *args)
        return self._call("js", src)

    execute_script = evaluate

    # --- elements ---
    def query_selector_all(self, selector: str) -> list:
        """Every element matching ``selector`` as a plain dict (tag, id, name, type, href, src, value, text)."""
        return self._call("js_call", _ELEMENT_INFO_JS, selector) or []

    def query_selector(self, selector: str):
        found = self.query_selector_all(selector)
        return found[0] if found else None

    def inner_text(self, selector: str, **_ignored):
        return self._call("js_call", "(s) => { const e = document.querySelector(s); "
                          "return e ? e.innerText : null }", selector)

    text_content = inner_text

    def inner_html(self, selector: str, **_ignored):
        return self._call("js_call", "(s) => { const e = document.querySelector(s); "
                          "return e ? e.innerHTML : null }", selector)

    def get_attribute(self, selector: str, name: str, **_ignored):
        return self._call("js_call", "(s, n) => { const e = document.querySelector(s); "
                          "return e ? e.getAttribute(n) : null }", selector, name)

    def is_visible(self, selector: str, **_ignored) -> bool:
        return bool(self._call("wait_for_element", selector, timeout=0.01, visible=True))

    def click(self, selector: str, timeout: Any = None, **_ignored) -> None:
        """Real mouse click at the element's centre (scrolled into view); a zero-size element gets el.click()."""
        if timeout:
            self.wait_for_selector(selector, timeout=timeout)
        target = self._call("js_call", _CLICK_TARGET_JS, selector)
        if target is None:
            raise RuntimeError(f"click: element not found: {selector!r}")
        if not target.get("clicked"):
            self._call("click_at_xy", target["x"], target["y"])

    def fill(self, selector: str, value: Any, timeout: Any = None, **_ignored) -> None:
        self._call("fill_input", selector, str(value), timeout=_seconds(timeout) if timeout else 0.0)

    def type(self, selector: str, text: Any, **_ignored) -> None:
        self._call("fill_input", selector, str(text), clear_first=False)

    send_keys = type

    def press(self, selector_or_key: str, key: Any = None, **_ignored) -> None:
        """``press("Enter")`` or Playwright's ``press(selector, "Enter")`` (focuses the element first)."""
        if key is None:
            return self._call("press_key", selector_or_key)
        self._call("js_call", "(s) => { const e = document.querySelector(s); if (e) e.focus() }", selector_or_key)
        return self._call("press_key", key)

    def select_option(self, selector: str, value: Any, **_ignored) -> None:
        self._call("js_call", "(s, v) => { const e = document.querySelector(s); if (!e) throw new Error("
                   "'select_option: element not found: ' + s); e.value = v; "
                   "e.dispatchEvent(new Event('input', {bubbles: true})); "
                   "e.dispatchEvent(new Event('change', {bubbles: true})) }", selector, str(value))

    def set_input_files(self, selector: str, files: Any, **_ignored) -> None:
        self._call("upload_file", selector, files)

    # --- waiting ---
    def wait_for_selector(self, selector: str, timeout: Any = 10000, state: str = "attached", **_ignored) -> dict:
        """Playwright semantics: ``timeout`` in ms, raises TimeoutError when the element never shows up."""
        if not self._call("wait_for_element", selector, timeout=_seconds(timeout, 10.0),
                          visible=state == "visible"):
            raise TimeoutError(f"wait_for_selector: {selector!r} not found within {_seconds(timeout, 10.0):g}s")
        return self.query_selector(selector) or {}

    def wait_for_load_state(self, state: Any = "load", timeout: Any = None, **_ignored) -> bool:
        if state == "networkidle":
            return self._call("wait_for_network_idle", timeout=_seconds(timeout, 10.0))
        return self._call("wait_for_load", timeout=_seconds(timeout, 15.0))

    def wait_for_timeout(self, ms: Any) -> None:
        self._call("wait", float(ms) / 1000.0)

    # --- capture / network ---
    def screenshot(self, path: Any = None, full_page: bool = False, **_ignored) -> str:
        return self._call("capture_screenshot", path, full=full_page)

    save_screenshot = screenshot

    def cookies(self, *urls: str) -> list:
        params = {"urls": list(urls)} if urls else {}
        return self._call("cdp", "Network.getCookies", **params).get("cookies", [])

    get_cookies = cookies

    def add_cookies(self, cookies: list) -> None:
        self._call("cdp", "Network.setCookies", cookies=list(cookies))

    def set_extra_http_headers(self, headers: dict) -> None:
        """Send these headers on every request of the attached tab (until changed)."""
        self._call("cdp", "Network.enable")
        self._call("cdp", "Network.setExtraHTTPHeaders", headers={str(k): str(v) for k, v in headers.items()})

    def set_user_agent(self, user_agent: str) -> None:
        self._call("cdp", "Network.setUserAgentOverride", userAgent=str(user_agent))

    def request(self, url: str, headers: Any = None, timeout: float = 20.0) -> str:
        """Plain HTTP GET outside the browser (the harness's http_get)."""
        return self._call("http_get", url, headers=headers, timeout=timeout)

    # --- tabs / lifecycle ---
    def new_page(self, url: Any = None, **_ignored) -> "BrowserFacade":
        self._call("new_tab", url or "about:blank")
        if url:
            self._call("wait_for_load")
        return self

    new_tab = new_page

    def new_context(self, **_ignored) -> "BrowserFacade":
        return self

    @property
    def pages(self) -> list:
        return [self]

    contexts = pages

    def tabs(self) -> list:
        return self._call("list_tabs", include_chrome=False)

    def close(self, *_args, **_kwargs) -> None:
        """No-op: the browser session outlives this call on purpose (close a tab with close_tab())."""

    quit = close

    def __getattr__(self, name: str):
        helpers = object.__getattribute__(self, "_h")
        value = getattr(helpers, name, None) if not name.startswith("_") else None
        if callable(value):
            return value
        raise AttributeError(
            f"browser/page has no {name!r}. These are Hermes' synchronous Playwright-style aliases over the "
            "browser_exec helpers (no await, no Playwright/Selenium objects): goto, title, url, content, text, "
            "evaluate, click, fill, type, press, wait_for_selector, wait_for_load_state, query_selector_all, "
            "inner_text, get_attribute, screenshot, cookies, set_extra_http_headers, new_page, close; plus every "
            "helper (page_info, js, js_call, cdp, new_tab, fill_input, click_at_xy, capture_screenshot, ...).")

    def __repr__(self) -> str:
        return "<browser_exec browser/page alias: sync Playwright-style methods over the harness helpers>"


def _seconds(timeout: Any, default: float = 10.0) -> float:
    """Playwright timeouts are milliseconds; small numbers are taken as seconds already."""
    if timeout is None:
        return default
    t = float(timeout)
    return t / 1000.0 if t > 100 else t


# --- hermes_tools inside browser_exec -------------------------------------------------------------------
# execute_code scripts do `from hermes_tools import read_file, terminal, ...`; a model that moves such a script
# into browser_exec died with "ModuleNotFoundError: No module named 'hermes_tools'" (seen live on TARS). The
# harness runs on the same machine as Hermes with full Python, so the local tools are implemented here
# directly (same names, arguments and dict results); tools that need the agent (web_search, web_extract,
# patch) raise an ImportError that says what to use instead.
_HERMES_TOOLS_ELSEWHERE = {
    "web_search": "call the web_search tool directly (outside browser_exec), or search in the browser itself",
    "web_extract": "use http_get(url) for the raw page, or page.goto(url) + page.text() for the rendered text",
    "patch": "read_file + str.replace + write_file here, or the patch tool outside browser_exec",
    "browser_exec": "you are already inside browser_exec: call the helpers (page.goto, js, ...) directly",
}


def _ht_read_file(path: str, offset: int = 1, limit: int = 2000) -> dict:
    """Read a file (1-indexed lines). Returns dict with "content" and "total_lines"."""
    try:
        with open(os.path.expanduser(path), encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines(True)
    except OSError as e:
        return {"error": str(e)}
    start = max(int(offset or 1), 1) - 1
    return {"content": "".join(lines[start:start + int(limit or 2000)]), "total_lines": len(lines),
            "path": os.path.abspath(os.path.expanduser(path))}


def _ht_write_file(path: str, content: str, cross_profile: bool = False) -> dict:
    """Write content to a file (always overwrites; parent dirs created). Returns dict with status."""
    full = os.path.abspath(os.path.expanduser(path))
    try:
        os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content if isinstance(content, str) else str(content))
    except OSError as e:
        return {"error": str(e)}
    return {"status": "ok", "path": full, "bytes": len(content.encode("utf-8", "replace"))}


def _ht_terminal(command: str, timeout: Any = None, workdir: Any = None) -> dict:
    """Run a shell command (foreground only). Returns dict with "output" and "exit_code"."""
    import subprocess
    try:
        proc = subprocess.run(command, shell=True, cwd=os.path.expanduser(workdir) if workdir else None,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                              timeout=float(timeout) if timeout else 180)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return {"output": out, "exit_code": 124, "error": f"timed out after {e.timeout}s"}
    return {"output": proc.stdout, "exit_code": proc.returncode}


def _ht_search_files(pattern: str, target: str = "content", path: str = ".", file_glob: Any = None,
                     limit: int = 50, offset: int = 0, output_mode: str = "content", context: int = 0,
                     order: str = "discovery") -> dict:
    """Search file contents (target="content", regex) or find files by name (target="files", glob).
    Returns dict with "matches"."""
    import fnmatch
    root = os.path.expanduser(path or ".")
    matches: list = []
    rx = re.compile(pattern) if target != "files" else None
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("node_modules", "__pycache__")]
        for name in filenames:
            full = os.path.join(dirpath, name)
            if target == "files":
                if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(full, pattern):
                    matches.append({"path": full})
                continue
            if file_glob and not fnmatch.fnmatch(name, file_glob):
                continue
            try:
                with open(full, encoding="utf-8", errors="strict") as f:
                    for no, line in enumerate(f, 1):
                        if rx.search(line):
                            matches.append({"path": full, "line": no, "content": line.rstrip("\n")[:500]})
            except (OSError, UnicodeDecodeError):
                continue
            if len(matches) >= offset + limit:
                break
        if len(matches) >= offset + limit:
            break
    return {"matches": matches[offset:offset + limit], "total_count": len(matches)}


def _ht_json_parse(text: str):
    """Parse JSON tolerant of control characters and a UTF-8 BOM (strict=False)."""
    if isinstance(text, str) and text.startswith("﻿"):
        text = text[1:]
    return json.loads(text, strict=False)


def _ht_shell_quote(s: str) -> str:
    """Shell-escape a string for safe interpolation into terminal() commands."""
    import shlex
    return shlex.quote(s)


def _ht_retry(fn, max_attempts: int = 3, delay: float = 2):
    """Retry fn up to max_attempts times with exponential backoff."""
    import time
    last_err = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — the caller's own retry policy
            last_err = e
            if attempt < max_attempts - 1:
                time.sleep(delay * (2 ** attempt))
    raise last_err


def make_hermes_tools_module(helpers: Any = None):
    """A ``hermes_tools`` module for browser_exec code: the local tools of execute_code's module, plus the
    browser helpers and the ``browser``/``page`` alias, so ``from hermes_tools import *`` costs nothing."""
    import types
    mod = types.ModuleType("hermes_tools", "Hermes tools inside browser_exec (local implementations).")
    for name, fn in (("read_file", _ht_read_file), ("write_file", _ht_write_file), ("terminal", _ht_terminal),
                     ("search_files", _ht_search_files), ("json_parse", _ht_json_parse),
                     ("shell_quote", _ht_shell_quote), ("retry", _ht_retry)):
        fn.__name__ = fn.__qualname__ = name
        setattr(mod, name, fn)
    mod.__all__ = ["read_file", "write_file", "terminal", "search_files", "json_parse", "shell_quote", "retry"]

    def __getattr__(name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        if helpers is not None and not name.startswith("_") and getattr(helpers, name, None) is not None:
            return getattr(helpers, name)  # browser helpers and the browser/page alias
        where = _HERMES_TOOLS_ELSEWHERE.get(name, "it does not exist in browser_exec's hermes_tools")
        raise AttributeError(f"hermes_tools.{name} is not available inside browser_exec: {where}. "
                             f"Available here: {', '.join(mod.__all__)}, plus every browser helper.")
    mod.__getattr__ = __getattr__
    return mod


# Names a model reaches for from Playwright / browser-use / Selenium habits, bound to the one facade.
FACADE_NAMES = ("browser", "page", "context", "tab", "driver")


def _is_harness_helper(fn: Any) -> bool:
    """True for the harness's own helper; a same-named function from the agent's workspace
    ``agent_helpers.py`` (loaded into the helpers module at import) is the agent's choice."""
    return callable(fn) and getattr(fn, "__module__", "") == _HARNESS_MODULE


# Which browser the tabs may be activated on, decided by browser_exec from the route it resolved.
ACTIVATE_NEVER = "never"        # local, connected or real-profile Chrome: a human may be looking at it
ACTIVATE_ALWAYS = "always"      # a cloud provider's session whose CDP endpoint Hermes itself resolved
ACTIVATE_IF_CLOUD = "if-cloud"  # BU_AUTOSPAWN: the harness picks the browser (a listening local Chrome wins)


def _harness_daemon_is_cloud() -> bool:
    """True only when the live harness daemon says it drives a Browser Use cloud browser (it was started
    with that browser's id). Asked per call, after the harness has chosen or replaced its daemon; an
    unreachable or older daemon counts as not cloud."""
    from browser_harness import admin
    return admin.daemon_browser_kind() == "cloud"


def _activation_check(mode: str) -> Callable[[], bool]:
    if mode == ACTIVATE_IF_CLOUD:
        return _harness_daemon_is_cloud
    return (lambda: True) if mode == ACTIVATE_ALWAYS else (lambda: False)


def install(helpers: Any, activate: str = ACTIVATE_NEVER) -> None:
    """Rebind the helpers on the ``browser_harness.helpers`` module before ``browser_harness.run`` star-imports
    them, so the agent's code, the harness's step tracer and recorder all see these. Activation is for
    browsers no human is watching (cloud): there a background tab only costs throttling and blank
    screenshots, so new tabs and hidden tabs being captured are brought to the front; on a user's own
    Chrome the harness deliberately leaves the visible tab alone. ``activate`` is an ``ACTIVATE_*`` mode."""
    check = _activation_check(activate)
    if _is_harness_helper(helpers.capture_screenshot):
        helpers.capture_screenshot = make_capture_screenshot(helpers.cdp, helpers.current_tab,
                                                             activate_hidden=check)
    if activate != ACTIVATE_NEVER and _is_harness_helper(helpers.new_tab):
        helpers.new_tab = make_new_tab(helpers.new_tab, helpers.cdp, activate=check)
    # A js_call the agent's workspace agent_helpers.py already defines is the agent's choice.
    if not callable(getattr(helpers, "js_call", None)):
        helpers.js_call = make_js_call(helpers.js)
    # Playwright/Selenium-style names; one the agent's agent_helpers.py defines is left alone.
    facade = BrowserFacade(helpers)
    for name in FACADE_NAMES:
        if getattr(helpers, name, None) is None:
            setattr(helpers, name, facade)


_HARNESS_MODULE_ARGS = ["-m", "browser_harness.run"]
# The harness exec()s the agent's code as "<string>", the same name `python -c` gives this launcher, so a
# traceback quoted the LAUNCHER's lines next to the agent's line numbers (seen live: a NameError on `browser`
# pointed at "spec = importlib..."). The launcher reads stdin itself and registers the agent's code under
# "<string>" so tracebacks quote the agent's own lines; the harness then reads the same code back from stdin.
_LAUNCHER = """\
import importlib.util, io, linecache, runpy, sys
if not sys.stdin.isatty():
    _code = sys.stdin.read(); sys.stdin = io.StringIO(_code)
    linecache.cache['<string>'] = (len(_code), None, _code.splitlines(True), '<string>')
spec = importlib.util.spec_from_file_location('hermes_browser_use_shot', {path!r})
shot = importlib.util.module_from_spec(spec); spec.loader.exec_module(shot)
import browser_harness.helpers
shot.install(browser_harness.helpers, activate={activate!r})
if importlib.util.find_spec('hermes_tools') is None:  # execute_code's imports work here too
    sys.modules['hermes_tools'] = shot.make_hermes_tools_module(browser_harness.helpers)
runpy.run_module('browser_harness.run', run_name='__main__', alter_sys=True)
"""


def harness_command(cmd: list[str], activate: str) -> list[str]:
    """``python -m browser_harness.run`` as a launcher that installs these helpers first. The model's code
    still arrives untouched on stdin (no preamble shifting its traceback line numbers). This file is loaded
    by path: the harness interpreter has no Hermes checkout on sys.path."""
    if cmd[1:] != _HARNESS_MODULE_ARGS:
        return cmd
    return [cmd[0], "-c", _LAUNCHER.format(path=os.path.abspath(__file__), activate=activate)]
