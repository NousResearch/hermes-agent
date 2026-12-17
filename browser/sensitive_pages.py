"""Sensitive-page shield for the agent's browser (``browser.sensitive_pages: shield``).

While the shield is on, a page that asks for a password, a card or a one-time code is the user's to
handle. Every ``browser_exec`` call runs inside a :class:`ShieldWatch`, a short-lived CDP connection
of its own to the same browser:

- before the call, every open tab, popup and frame (cross-site payment iframes are separate targets)
  is checked; a sensitive one the user has not handed back stops the call before any input reaches
  the page;
- during the call, a watcher installed in an isolated world of every frame (so the page cannot see
  or remove it) reports a sensitive field the moment one renders, so a sign-in page the call passes
  through and leaves still counts;
- after the call, the check runs again. Anything sensitive, or any frame that could not be checked,
  withholds the WHOLE result: output and stderr are dropped and the screenshots and workspace files
  the call wrote are deleted, because a mask that cannot be verified is no mask;
- when the call ends, the watcher's timer, observer and listener are torn down in every frame, so a page
  that stays open is not scanned between calls.

The user hands a page back through the session's approval prompt. A handback approves the exact
pages listed (origin + path), for this task in this browser only: a replacement browser asks again,
and any teardown of the task's browser session ends it. The browser is checked again after the
user answers, so a call never runs on a page the answer did not cover. Any other sensitive page
stays withheld. Output captured before the handback is never released.

A withheld call removes only what it wrote: workspace files new since the call started, the appended
part of a workspace file it grew, and the screenshots its own process saved (each logged per call with
a digest of its bytes, and deleted only while the file still holds those bytes). Earlier files, a
screenshot a failed capture never replaced, screenshots any other call saves meanwhile (also over the
same path), and the harness's socket and pid stay.
Links, named pipes and other special entries are never opened or removed, and an earlier file the shield
could not read stays. A call whose screenshot log cannot be created does not run.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import stat
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from agent.i18n import t
from agent.memory_provider import spawn_context_thread
from agent.proxy_bypass import loopback_connect_kwargs
from browser import site_grants

logger = logging.getLogger(__name__)

SHIELD_MODE = "shield"
_WORLD = "hermes-sensitive-shield"
_BINDING = "__hermesSensitivePage"
_CDP_TIMEOUT_S = 5.0
_HANDBACK_ROUNDS = 3  # the user moved on to yet another protected page this many times: stop asking
_SHADOW_POLL_MS = 250  # backstop if the page replaced the attachShadow hook below
_SHADOW_EVENT = "__hermes-shadow-attached"
_STOP = "__hermesShieldStop"  # the in-page watcher's teardown, in the isolated world only
_IMAGE_PATH_RE = re.compile(r"((?:[A-Za-z]:[\\/]|/)[^\s\"']+?\.(?:png|jpe?g|webp))", re.IGNORECASE)

# Rendered fields only: a login form hidden in a closed menu shows the user nothing and holds nothing.
_CHECK_FN = r"""
function __hermesSensitiveKinds() {
  const kinds = new Set();
  const card = /(^|[^a-z])(card.?num|cc.?num|cardnumber|cvc|cvv|csc|security.?code)/i;
  const visit = (root) => {
    for (const el of root.querySelectorAll('input, select, textarea')) {
      if (!el.getClientRects().length) continue;
      const type = (el.getAttribute('type') || '').toLowerCase();
      if (type === 'hidden') continue;
      const ac = (el.getAttribute('autocomplete') || '').toLowerCase();
      if (type === 'password' || /\b(current|new)-password\b/.test(ac)) kinds.add('sign-in');
      if (/\bcc-(number|csc|exp|exp-month|exp-year)\b/.test(ac)
          || card.test(el.name || '') || card.test(el.id || '')) kinds.add('payment');
      if (/\bone-time-code\b/.test(ac)) kinds.add('one-time-code');
    }
    for (const el of root.querySelectorAll('*')) if (el.shadowRoot) visit(el.shadowRoot);
  };
  if (document.documentElement) visit(document);
  return {kinds: [...kinds], url: location.origin + location.pathname};
}
"""
CHECK_EXPRESSION = "(() => {" + _CHECK_FN + "return __hermesSensitiveKinds(); })()"
# Installed on every new document of every attached target, in an isolated world.
WATCH_SOURCE = "(() => {" + _CHECK_FN + f"""
  const report = () => {{
    try {{
      const r = __hermesSensitiveKinds();
      if (r.kinds.length) {_BINDING}(JSON.stringify(r));
    }} catch (e) {{}}
  }};
  // A field added inside a shadow root never reaches an observer on the document, so every open shadow
  // root found is observed too: at start, on each mutation, and on a short poll for roots attached later.
  const opts = {{subtree: true, childList: true, attributes: true}};
  const observed = new WeakSet();
  const observeRoots = (root) => {{
    for (const el of root.querySelectorAll('*')) {{
      const sr = el.shadowRoot;
      if (sr && !observed.has(sr)) {{ observed.add(sr); observer.observe(sr, opts); observeRoots(sr); }}
    }}
  }};
  const observer = new MutationObserver(() => {{ report(); observeRoots(document); }});
  // SHADOW_HOOK_SOURCE announces each new shadow root the moment the page attaches it, so a field put in
  // one and removed again within a poll interval is still seen.
  const onShadow = () => {{ observeRoots(document); report(); }};
  let timer = null;
  const start = () => {{
    observer.observe(document, opts);
    observeRoots(document);
    report();
    timer = setInterval(onShadow, {_SHADOW_POLL_MS});
  }};
  // One watcher per world: a previous call's (its teardown never ran) stops first. The call's end runs
  // STOP_WATCHERS so nothing keeps scanning a page that stays open.
  if (globalThis.{_STOP}) globalThis.{_STOP}();
  // Every document a call opens, a redirect page it passes through included, for restricted site access.
  try {{ {_BINDING}(JSON.stringify({{visit: location.href}})); }} catch (e) {{}}
  globalThis.{_STOP} = () => {{
    clearInterval(timer);
    observer.disconnect();
    document.removeEventListener({_SHADOW_EVENT!r}, onShadow, true);
    document.removeEventListener('readystatechange', start);
    delete globalThis.{_STOP};
  }};
  document.addEventListener({_SHADOW_EVENT!r}, onShadow, true);
  if (document.documentElement) start(); else document.addEventListener('readystatechange', start, {{once: true}});
}})()"""
STOP_WATCHERS = f"(() => {{ if (globalThis.{_STOP}) globalThis.{_STOP}(); return true; }})()"


def shield_enabled() -> bool:
    """True when this profile's ``browser.sensitive_pages`` is ``shield`` (default ``off``)."""
    from browser.session_cloud import browser_cfg
    return browser_cfg("sensitive_pages", "off", lambda v: str(v).strip().lower()) == SHIELD_MODE


def page_key(url: str) -> str:
    """The identity a handback approves: origin + path, never the query (tokens, card ids live there)."""
    parts = urlsplit(url or "")
    return f"{parts.scheme}://{parts.netloc}{parts.path or '/'}" if parts.scheme else (url or "")


# Main world (isolated worlds have their own prototypes): every attachShadow call fires a DOM event the
# isolated watcher listens for. It only signals; the check itself stays out of the page's reach.
SHADOW_HOOK_SOURCE = f"""(() => {{
  const proto = Element.prototype, attach = proto.attachShadow;
  if (!attach || attach.__hermesShadowHook) return;
  const hooked = function (init) {{
    const root = attach.call(this, init);
    try {{ this.dispatchEvent(new Event({_SHADOW_EVENT!r}, {{bubbles: true, composed: true}})); }} catch (e) {{}}
    return root;
  }};
  Object.defineProperty(hooked, '__hermesShadowHook', {{value: true}});
  proto.attachShadow = hooked;
}})()"""


@dataclass(frozen=True)
class SensitiveFrame:
    url: str
    kinds: tuple[str, ...]

    @property
    def key(self) -> str:
        return page_key(self.url)

    def describe(self) -> str:
        return f"{' / '.join(self.kinds)} page {self.key}"


@dataclass
class ShieldVerdict:
    sensitive: list[SensitiveFrame] = field(default_factory=list)
    unverifiable: Optional[str] = None  # why the browser could not be checked (withholds everything)
    urls: list[str] = field(default_factory=list)  # every frame open now, and every document opened since start

    @property
    def origins(self) -> set[str]:
        return site_grants.origins_of(self.urls)


# Pages the user handed back, per (task, browser endpoint): only these stay readable while sensitive. The
# endpoint names one browser process (its devtools id), so a replacement browser never inherits a handback.
_handed_back: dict[tuple[str, str], set[str]] = {}
_handed_back_lock = threading.Lock()


def _approved(task_key: str, browser: str) -> set[str]:
    with _handed_back_lock:
        return set(_handed_back.get((task_key, browser), ()))


def hand_back(task_key: str, browser: str, frames: list[SensitiveFrame]) -> None:
    with _handed_back_lock:
        _handed_back.setdefault((task_key, browser), set()).update(f.key for f in frames)


def forget_task(task_key: str) -> None:
    """End every handback of ``task_key`` (called on every teardown of one of its browser sessions)."""
    with _handed_back_lock:
        for key in [k for k in _handed_back if k[0] == task_key]:
            del _handed_back[key]


class ShieldWatch:
    """One CDP connection to the browser for the length of one browser_exec call (see module doc)."""

    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self._loop = asyncio.new_event_loop()
        self._thread = spawn_context_thread(self._loop.run_forever, name="sensitive-page-shield")
        self._ws: Any = None
        self._next_id = 1
        self._pending: dict[int, asyncio.Future] = {}
        self._sessions: dict[str, dict[str, Any]] = {}  # sessionId -> {"targetId", "type"}
        self._setup_tasks: list[asyncio.Task] = []
        self._unwatched: set[str] = set()  # sessions whose watcher could not be installed: never trusted
        self._seen: dict[str, SensitiveFrame] = {}
        self._visited: set[str] = set()
        self._reader: Optional[asyncio.Task] = None

    # ── sync API ──
    def start(self) -> None:
        self._thread.start()
        self._call(self._connect(), timeout=_CDP_TIMEOUT_S * 3)

    def check(self) -> ShieldVerdict:
        """Current state of every tab and frame, plus everything the watcher saw since ``start``."""
        try:
            current = self._call(self._check_all(), timeout=_CDP_TIMEOUT_S * 6)
        except Exception as exc:  # health: allow BLE001 -- any CDP failure means the view is unverified
            return ShieldVerdict(unverifiable=f"{type(exc).__name__}: {exc}"[:200])
        merged = {f.key: f for f in list(self._seen.values()) + current.sensitive}
        return ShieldVerdict(sensitive=list(merged.values()), unverifiable=current.unverifiable,
                             urls=current.urls + sorted(self._visited))

    def reset_seen(self) -> None:
        """Start the watch window over (the user handled the pages the watcher saw while they were asked)."""
        self._call(self._clear_seen(), timeout=_CDP_TIMEOUT_S)

    def stop(self) -> None:
        with contextlib.suppress(Exception):
            self._call(self._close(), timeout=3)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=3)

    def _call(self, coro, *, timeout: float):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=timeout)

    # ── loop side ──
    async def _clear_seen(self) -> None:
        self._seen.clear()

    async def _connect(self) -> None:
        from websockets.asyncio.client import connect
        self._ws = await connect(self.ws_url, max_size=None, open_timeout=_CDP_TIMEOUT_S,
                                 **loopback_connect_kwargs(self.ws_url))
        self._reader = asyncio.create_task(self._read())
        # Browser-level auto-attach reaches every existing and new page (popups included).
        await self._cdp("Target.setAutoAttach", {"autoAttach": True, "waitForDebuggerOnStart": False, "flatten": True,
                                                 "filter": [{"type": "page"}, {"type": "iframe"}]})
        await self._attach_missing()

    async def _close(self) -> None:
        if self._ws is not None:
            with contextlib.suppress(Exception):  # bounded: the socket always closes inside stop()'s timeout
                await asyncio.wait_for(self._stop_page_watchers(), 2)
            await self._ws.close()
        if self._reader is not None:
            self._reader.cancel()

    async def _cdp(self, method: str, params: Optional[dict] = None, session_id: Optional[str] = None) -> dict:
        call_id = self._next_id
        self._next_id += 1
        fut = asyncio.get_running_loop().create_future()
        self._pending[call_id] = fut
        msg: dict[str, Any] = {"id": call_id, "method": method, "params": params or {}}
        if session_id:
            msg["sessionId"] = session_id
        await self._ws.send(json.dumps(msg))
        try:
            reply = await asyncio.wait_for(fut, _CDP_TIMEOUT_S)
        finally:
            self._pending.pop(call_id, None)
        if "error" in reply:
            raise RuntimeError(f"{method}: {reply['error'].get('message')}")
        return reply.get("result") or {}

    async def _read(self) -> None:
        async for raw in self._ws:
            msg = json.loads(raw)
            if "id" in msg:
                if (fut := self._pending.get(msg["id"])) is not None and not fut.done():
                    fut.set_result(msg)
                continue
            handler = _EVENTS.get(msg.get("method", ""))
            if handler is not None:
                handler(self, msg.get("params") or {}, msg.get("sessionId"))

    def _on_attached(self, params: dict, _session: Optional[str]) -> None:
        sid, info = params.get("sessionId"), params.get("targetInfo") or {}
        if sid and info.get("type") in {"page", "iframe"} and sid not in self._sessions:
            self._sessions[sid] = {"targetId": info.get("targetId"), "type": info.get("type")}
            self._setup_tasks.append(asyncio.create_task(self._instrument(sid)))

    def _on_detached(self, params: dict, _session: Optional[str]) -> None:
        self._sessions.pop(params.get("sessionId", ""), None)

    def _on_binding(self, params: dict, _session: Optional[str]) -> None:
        if params.get("name") != _BINDING:
            return
        with contextlib.suppress(ValueError, TypeError, AttributeError):
            payload = json.loads(params.get("payload") or "{}")
            if "visit" in payload:
                self._visited.add(str(payload["visit"]))
                return
            frame = SensitiveFrame(url=str(payload.get("url") or ""), kinds=tuple(sorted(payload.get("kinds") or ())))
            if frame.kinds:
                self._seen[frame.key] = frame

    async def _instrument(self, sid: str) -> None:
        """Watcher + binding in the isolated world, and nested auto-attach so cross-site frames attach too."""
        try:
            await self._cdp("Page.enable", session_id=sid)
            await self._cdp("Runtime.enable", session_id=sid)
            await self._cdp("Runtime.addBinding", {"name": _BINDING, "executionContextName": _WORLD}, sid)
            await self._cdp("Page.addScriptToEvaluateOnNewDocument",
                            {"source": WATCH_SOURCE, "worldName": _WORLD, "runImmediately": True}, sid)
            await self._cdp("Page.addScriptToEvaluateOnNewDocument",
                            {"source": SHADOW_HOOK_SOURCE, "runImmediately": True}, sid)
            await self._cdp("Target.setAutoAttach", {"autoAttach": True, "waitForDebuggerOnStart": False,
                                                     "flatten": True}, sid)
        except Exception as exc:  # health: allow BLE001 -- recorded: check() reports this call unverifiable
            # Even a target that detached mid-setup counts: it may have shown a form nobody watched.
            self._unwatched.add(sid)
            logger.debug("sensitive-page watcher setup failed on %s: %s", sid[:12], exc)
        finally:
            # A popup can be created paused for its opener's debugger; never leave one waiting on us.
            with contextlib.suppress(Exception):
                await self._cdp("Runtime.runIfWaitingForDebugger", session_id=sid)

    async def _attach_missing(self) -> None:
        targets = (await self._cdp("Target.getTargets")).get("targetInfos") or []
        attached = {s["targetId"] for s in self._sessions.values()}
        for info in targets:
            if info.get("type") in {"page", "iframe"} and info.get("targetId") not in attached:
                reply = await self._cdp("Target.attachToTarget", {"targetId": info["targetId"], "flatten": True})
                self._on_attached({"sessionId": reply.get("sessionId"), "targetInfo": info}, None)
        if self._setup_tasks:
            await asyncio.gather(*self._setup_tasks, return_exceptions=True)
            self._setup_tasks.clear()

    async def _in_every_frame(self, expression: str):
        """Evaluate ``expression`` in the shield's isolated world of every frame this watch reaches (a
        cross-site frame through its own session). Yields ``(frame, reply)``."""
        own_targets = {s["targetId"] for s in self._sessions.values()}
        for sid, info in list(self._sessions.items()):
            tree = (await self._cdp("Page.getFrameTree", session_id=sid)).get("frameTree") or {}
            for frame in _frames(tree):
                if frame.get("id") in own_targets and frame.get("id") != info["targetId"]:
                    continue
                world = await self._cdp("Page.createIsolatedWorld",
                                        {"frameId": frame["id"], "worldName": _WORLD}, sid)
                yield frame, await self._cdp("Runtime.evaluate", {"expression": expression, "returnByValue": True,
                                                                  "contextId": world["executionContextId"]}, sid)

    async def _stop_page_watchers(self) -> None:
        """Clear every watcher's timer, observer and listener before the connection goes: the page may
        stay open long after this call."""
        async for _frame, _reply in self._in_every_frame(STOP_WATCHERS):
            pass

    async def _check_all(self) -> ShieldVerdict:
        await self._attach_missing()
        verdict = ShieldVerdict()
        if self._unwatched:
            verdict.unverifiable = "a tab or frame could not be watched"
        async for frame, reply in self._in_every_frame(CHECK_EXPRESSION):
            verdict.urls.append(str(frame.get("url") or ""))
            if reply.get("exceptionDetails"):
                verdict.unverifiable = f"a frame of {page_key(frame.get('url', ''))} could not be checked"
                continue
            value = (reply.get("result") or {}).get("value") or {}
            if value.get("kinds"):
                verdict.sensitive.append(SensitiveFrame(url=str(value.get("url") or frame.get("url") or ""),
                                                        kinds=tuple(sorted(value["kinds"]))))
        return verdict


_EVENTS: dict[str, Callable[[ShieldWatch, dict, Optional[str]], None]] = {
    "Target.attachedToTarget": ShieldWatch._on_attached,
    "Target.detachedFromTarget": ShieldWatch._on_detached,
    "Runtime.bindingCalled": ShieldWatch._on_binding,
}


def _frames(tree: dict) -> list[dict]:
    out, stack = [], [tree]
    while stack:
        node = stack.pop()
        if frame := node.get("frame"):
            out.append(frame)
        stack.extend(node.get("childFrames") or ())
    return out


def _unapproved(verdict: ShieldVerdict, task_key: str, browser: str) -> list[SensitiveFrame]:
    approved = _approved(task_key, browser)
    return [f for f in verdict.sensitive if f.key not in approved]


def _ask_handback(frames: list[SensitiveFrame]) -> bool:
    """Ask the user to finish the sensitive step themselves and hand the browser back."""
    from approval.prompt import request_elicitation_consent
    pages = ", ".join(dict.fromkeys(f.key for f in frames))
    return request_elicitation_consent(
        t("approval.browser_handback_message", pages=pages), t("approval.browser_handback_description"),
        surface="browser-sensitive-page", title=t("approval.browser_handback_title")) == "accept"


def _regular(path: str) -> Optional[os.stat_result]:
    """``path``'s own stat when it is a regular file; links, pipes, sockets and devices are never a call's
    output to judge, and opening a named pipe would block until a writer shows up."""
    with contextlib.suppress(OSError):
        st = os.lstat(path)
        if stat.S_ISREG(st.st_mode):
            return st
    return None


def _walk(root: str) -> list[str]:
    return [p for d, _dirs, files in os.walk(root) for name in files if _regular(p := os.path.join(d, name))]


def _digest(path: str, size: int) -> str:
    """sha256 of the first ``size`` bytes of ``path``; refuses (OSError) anything swapped for a link or a
    special file since it was listed, without blocking on it."""
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
                 | getattr(os, "O_BINARY", 0))
    with open(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"not a regular file: {path}")
        while size > 0 and (chunk := f.read(min(1 << 20, size))):
            h.update(chunk)
            size -= len(chunk)
    return h.hexdigest()


# path -> (size, mtime_ns, sha256; "" when its content could not be read)
Snapshot = dict[str, tuple[int, int, str]]


def snapshot_outputs(roots: list[str]) -> Snapshot:
    """What already exists in the call's workspace: taken right before the call runs. A file whose content
    cannot be read is still recorded as existing, so the call can never pass it off as its own output."""
    out: Snapshot = {}
    for path in _candidates(roots):
        if st := _regular(path):
            try:
                digest = _digest(path, st.st_size)
            except OSError:
                digest = ""
            out[path] = (st.st_size, st.st_mtime_ns, digest)
    return out


def _candidates(roots: list[str]) -> list[str]:
    return [p for root in filter(None, roots) for p in _walk(root)]


def read_shots_log(log_path: Optional[str]) -> list[dict[str, str]]:
    """Screenshots this call's own process saved (``tools/browser_use_shot.py`` logs where, which bytes and
    its temp file before writing), so a withheld call never touches another call's screenshots in the
    shared temp dir. Malformed lines are skipped."""
    entries: list[dict[str, str]] = []
    if not log_path:
        return entries
    with contextlib.suppress(OSError):
        for line in Path(log_path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
            with contextlib.suppress(ValueError):
                entry = json.loads(line)
                if isinstance(entry, dict) and all(isinstance(entry.get(k), str) for k in ("path", "tmp", "sha256")):
                    entries.append(entry)
    return entries


def _discard_shots(shots: list[dict[str, str]]) -> tuple[list[str], set[str]]:
    """Delete the logged screenshots that still hold the bytes this call saved there, and the call's own
    unfinished temp files. A path that kept its earlier bytes (the capture failed) or that another call has
    since overwritten is left alone. Returns the removed names and every logged path."""
    removed, owned = [], {}
    for entry in shots:
        path, tmp = entry["path"], entry["tmp"]
        owned.setdefault(path, set()).add(entry["sha256"])
        name = os.path.basename(tmp)
        if (os.path.dirname(tmp) == os.path.dirname(path) and name.startswith(".shot-") and name.endswith(".tmp")
                and _regular(tmp)):
            with contextlib.suppress(OSError):
                os.unlink(tmp)
    for path, digests in owned.items():
        with contextlib.suppress(OSError):
            if (st := _regular(path)) and _digest(path, st.st_size) in digests:
                os.unlink(path)
                removed.append(Path(path).name)
    return removed, set(owned)


def _undo_write(path: str, prior: Optional[tuple[int, int, str]]) -> Optional[str]:
    """Remove what the call wrote to ``path``: a new file goes; a file it appended to is cut back to its
    earlier content; a file it rewrote goes. Untouched files stay, and so does an earlier file whose content
    could not be read before the call (nothing proves which bytes are the call's). Returns the name when
    something went."""
    st = _regular(path)
    if st is None:
        return None
    if prior is not None and ((st.st_size, st.st_mtime_ns) == prior[:2] or not prior[2]):
        return None
    if prior is not None and prior[2] and st.st_size >= prior[0] and _digest(path, prior[0]) == prior[2]:
        os.truncate(path, prior[0])
        os.utime(path, ns=(st.st_atime_ns, prior[1]))
        return f"{Path(path).name} (appended part)"
    os.unlink(path)
    return Path(path).name


def _discard_outputs(stdout: str, started: float, before: Snapshot, roots: list[str],
                     shots: list[dict[str, str]]) -> list[str]:
    """Delete what the withheld call wrote (see the module doc). Returns the names, never their contents."""
    removed = []
    for path in _candidates(roots):
        with contextlib.suppress(OSError):
            if name := _undo_write(path, before.get(path)):
                removed.append(name)
    # Screenshots the call's process logged, and any other image path it printed that was written during it.
    shot_names, logged = _discard_shots(shots)
    removed += shot_names
    for path in dict.fromkeys(p for p in _IMAGE_PATH_RE.findall(stdout or "") if p not in before and p not in logged):
        with contextlib.suppress(OSError):
            if (st := _regular(path)) and st.st_mtime >= started:
                os.unlink(path)
                removed.append(Path(path).name)
    return removed


def _refusal(frames: list[SensitiveFrame], unverifiable: Optional[str], *, ran: bool, handed_back: bool,
             removed: list[str]) -> dict[str, Any]:
    what = "; ".join(f.describe() for f in frames) or f"a page Hermes could not check ({unverifiable})"
    if handed_back:
        error = (f"The user handed the browser back ({what}). Output from this call was discarded because it was "
                 "captured while the page was protected; run your next step again.")
    else:
        error = (f"Protected page open: {what}. Hermes withheld the browser view and did not "
                 f"{'return this call' if ran else 'run this call'}. Ask the user to finish this step themselves "
                 "and hand the browser back; do not try to read, screenshot or type into it, and do not ask for "
                 "the password, card or code.")
    result: dict[str, Any] = {"success": False, "code": "sensitive_page_withheld", "error": error}
    if removed:
        result["discarded_files"] = removed
    return result


def _resolve_ws(cdp_url: str) -> str:
    from browser.session_cdp import resolve_cdp_override
    return resolve_cdp_override(cdp_url)


def active_guards() -> dict[str, bool]:
    """Which browser guards this profile turned on: the sensitive-page shield, restricted site access."""
    return {"shield": shield_enabled(), "sites": site_grants.restricted()}


def _clear_to_run(watch: ShieldWatch, task_key: str, browser: str, *, shield: bool = True, sites: bool = False,
                  once: Optional[set[str]] = None) -> Optional[dict[str, Any]]:
    """Check the browser before a call; ask for a grant for each open site that has none (restricted
    access), and for a handback while a protected page is open, checking again after each answer (the user
    may have moved on to another protected page). None = clear to run."""
    for round_no in range(_HANDBACK_ROUNDS):
        verdict = watch.check()
        blocked = _unapproved(verdict, task_key, browser) if shield else []
        if verdict.unverifiable:
            return _refusal(blocked, verdict.unverifiable, ran=False, handed_back=False, removed=[])
        if sites and (why := site_grants.admit(verdict.origins, once if once is not None else set())):
            return site_grants.refusal([], why, ran=False)
        if not blocked:
            return None
        if round_no == _HANDBACK_ROUNDS - 1 or not _ask_handback(blocked):
            return _refusal(blocked, verdict.unverifiable, ran=False, handed_back=False, removed=[])
        hand_back(task_key, browser, blocked)
        watch.reset_seen()  # what the watcher saw while the user was signing in was theirs to see
    return None  # pragma: no cover -- the loop always returns


def shielded(cdp_url: str, task_key: str, run: Callable[[], Any],
             discard: Callable[[Any], list[str]], *, shield: bool = True, sites: bool = False) -> tuple[bool, Any]:
    """Run one browser tool call under the active guards (``shield``: sensitive pages; ``sites``: restricted
    site access, see :mod:`browser.site_grants`). Returns ``(True, run())`` when the view may be shown, or
    ``(False, refusal dict)``; on a withheld call ``discard(outcome)`` deletes what it wrote first (also when
    ``run`` raised, e.g. timed out: ``outcome`` is then None). A call that raised on a page that may be shown
    re-raises."""
    if not cdp_url:
        return False, _refusal([], "this browser exposes no CDP endpoint to check", ran=False, handed_back=False,
                               removed=[])
    browser = _resolve_ws(cdp_url)
    watch = ShieldWatch(browser)
    raised: Optional[Exception] = None
    once: set[str] = set()  # sites the user allowed for this call only
    try:
        try:
            watch.start()
        except Exception as exc:  # health: allow BLE001 -- unverifiable browser: withhold, never guess
            return False, _refusal([], type(exc).__name__, ran=False, handed_back=False, removed=[])
        if (refused := _clear_to_run(watch, task_key, browser, shield=shield, sites=sites, once=once)) is not None:
            return False, refused
        try:
            outcome = run()
        except Exception as exc:  # health: allow BLE001 -- judged below; re-raised unless the page is withheld
            # The call's own process group is already gone (the runner kills it on timeout), so nothing
            # writes after the check below.
            outcome, raised = None, exc
        after = watch.check()
    finally:
        watch.stop()
    blocked = _unapproved(after, task_key, browser) if shield else []
    reached = site_grants.unadmitted(after.origins, once) if sites and not after.unverifiable else []
    if not (after.unverifiable or blocked or reached):
        if raised is not None:
            raise raised
        return True, outcome
    removed = discard(outcome)
    if not (after.unverifiable or blocked):
        refused = site_grants.refusal(reached, None, ran=True)
        if removed:
            refused["discarded_files"] = removed
        return False, refused
    handed_back = not after.unverifiable and _ask_handback(blocked)
    if handed_back:
        hand_back(task_key, browser, blocked)
    return False, _refusal(blocked, after.unverifiable, ran=True, handed_back=handed_back, removed=removed)


def guard_exec(env: dict, task_key: str, started: float, run: Callable[[], dict[str, Any]],
               *, discard_roots: list[str], shots_log: Optional[str], shield: bool = True,
               sites: bool = False) -> dict[str, Any]:
    """browser_exec under the shield: ``run`` returns ``{"proc": CompletedProcess}``; a withheld call returns
    the refusal dict instead, after deleting the screenshots (listed in ``shots_log``) and workspace files
    it wrote."""
    if not shots_log:
        # Without the per-call log a screenshot this call saves outside the workspace could not be found
        # again to withhold it: refuse before anything is captured.
        return _refusal([], "this call's screenshot log could not be created", ran=False, handed_back=False,
                        removed=[])
    before: Snapshot = {}

    def run_owned() -> dict[str, Any]:
        before.update(snapshot_outputs(discard_roots))
        return run()

    def discard(outcome: Optional[dict[str, Any]]) -> list[str]:
        stdout = getattr((outcome or {}).get("proc"), "stdout", "") or ""
        return _discard_outputs(stdout, started, before, discard_roots, read_shots_log(shots_log))

    _shown, result = shielded(env.get("BU_CDP_WS") or env.get("BU_CDP_URL") or "", task_key, run_owned, discard,
                              shield=shield, sites=sites)
    return result
