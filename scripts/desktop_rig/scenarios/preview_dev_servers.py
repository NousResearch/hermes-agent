"""Dev servers from the Browser bar: two worktrees of one stack, approval, readiness, a stuck server,
Restart, Stop all, and switching lanes from the composer's branch menu.

``RIG_LANE_A`` / ``RIG_LANE_B`` are two checkouts (a repo on ``main`` and its linked worktree on
``lane-b``) of a stack whose root ``npm run dev`` serves ``lane marker: <checkout folder>`` on
``$PORT``, whose ``api/`` serves JSON, and whose ``docs/`` prints a log and never listens. The
repo is opened as a project (the folder dialog itself is native, so the scenario passes the path).
Both legs open the Browser on the stack's default address with nothing listening (main's only
server action there is asking the model to restart it). A leg that has the Dev servers control then:
in lane A approves and runs the frontend and the API (both Ready) and opens the frontend; switches to
lane B through the composer's branch menu (Worktrees > lane-b), runs all three (the shared approval
covers two; ``docs`` asks, then fails readiness with its log), opens lane B's page, restarts its
frontend, stops all of lane B, and switches back to lane A whose servers are still Ready.
``RIG_FRAMES=<leg>`` also saves a frame per step and per poll to ``<run>/shots/frames-<leg>/`` for a video.

    RIG_LANE_A=/abs/app RIG_LANE_B=/abs/lane-b RIG_FRAMES=wtphead \\
    just desktop-rig shoot scripts/desktop_rig/scenarios/preview_dev_servers.py \\
        --expect "wtphead.lane_a_page=lane marker: app" --expect "wtphead.lane_b_page=lane marker: lane-b"
"""

import base64
import json
import os
import time

TRIGGER = '[data-slot="preview-servers-trigger"]'
POPOVER = '[data-slot="preview-servers"]'
SERVER_ROW = f'{POPOVER} [data-slot="preview-servers-server"]'
DEAD_DEFAULT = "http://127.0.0.1:4173/"
# A row's folder: the second mono line of its command block (``./``, ``api/``).
FOLDER_OF = "r => r.querySelectorAll('.font-mono')[1]?.innerText.trim()"
STUCK_TIMEOUT = 90  # the backend gives a server 60 s to answer


class _Frames:
    def __init__(self, leg):
        self.leg, self.on, self.n = leg, leg.name in os.environ.get("RIG_FRAMES", "").split(","), 0
        self.dir = leg.out_dir / f"frames-{leg.name}"
        self.times: list[tuple[str, float]] = []
        if self.on:
            self.dir.mkdir(parents=True, exist_ok=True)

    def grab(self):
        if not self.on:
            return
        data = self.leg.cdp("Page.captureScreenshot", format="jpeg", quality=88)["data"]
        self.n += 1
        name = f"{self.n:05d}.jpg"
        (self.dir / name).write_bytes(base64.b64decode(data))
        self.times.append((name, time.monotonic()))

    def hold(self, seconds: float):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.grab()
            time.sleep(0.15)

    def close(self):
        if self.on:
            (self.dir / "times.json").write_text(json.dumps(self.times), encoding="utf-8")


def _key(leg, key, code, vk):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk)


def _cwd(leg):
    return leg.eval("(async () => (await import('/src/store/session.ts')).$currentCwd.get())()")


def _park(leg):
    """Move the pointer off the toolbar so no tooltip sits over a shot."""
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=8, y=880)
    time.sleep(0.3)


def _press_js(leg, finder: str, frames):
    """Real mouse press on the element ``finder`` (a JS expression) returns."""
    leg.eval(f"({finder}).scrollIntoView({{block: 'center'}})")
    frames.hold(0.3)
    point = leg.eval(f"(() => {{ const r = ({finder}).getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()")
    leg._press(point)
    frames.hold(0.6)


def _switch_lane(leg, branch, path, frames):
    """Switch the chat to another worktree the way a user does: composer branch menu > Worktrees."""
    # Close the popover with its own button: an Escape that lands in the Browser pane means Back.
    if leg.eval(f"!!document.querySelector('{POPOVER}')"):
        leg.click(selector=TRIGGER)
        leg.wait_for(f"!document.querySelector('{POPOVER}')", 10, "the Dev servers popover to close")
    frames.hold(0.4)
    leg.eval("""document.querySelector('button[aria-label="New branch"]').focus()""")
    _key(leg, "Enter", "Enter", 13)
    item = f"[...document.querySelectorAll('[role=menuitem]')].find(e => e.innerText.trim() === {json.dumps(branch)})"
    leg.wait_for(f"!!{item}", 15, f"the {branch} worktree in the branch menu")
    frames.hold(1.0)
    _press_js(leg, item, frames)
    leg.wait_for(f"(async () => (await import('/src/store/session.ts')).$currentCwd.get() === {json.dumps(path)})()",
                 20, f"the chat to move to {path}")
    frames.hold(1.2)


def _ensure_browser(leg, url):
    if not leg.eval("!!document.querySelector('[data-slot=\"preview-browser-bar\"]')"):
        leg.eval(f"""(async () => {{ (await import('/src/store/preview.ts')).openPreview(
            {{ kind: 'url', label: 'Browser', source: {json.dumps(url)}, url: {json.dumps(url)} }}) }})()""")
    leg.wait_for("!!document.querySelector('[data-slot=\"preview-browser-bar\"]')", 30, "the Browser bar")


def _open_popover(leg, frames):
    if not leg.eval(f"!!document.querySelector('{POPOVER}')"):
        leg.click(selector=TRIGGER)
    leg.wait_for(f"!!document.querySelector('{POPOVER}')", 15, "the Dev servers popover")
    frames.hold(0.8)


def _row(kind_selector, folder):
    return (f"[...document.querySelectorAll('{POPOVER} {kind_selector}')]"
            f".find(r => ({FOLDER_OF})(r) === {json.dumps(folder)})")


def _run_recipe(leg, folder, frames):
    """Click Run on the launch command in ``folder`` (``./`` or ``api/``)."""
    _press_js(leg, _row('[data-slot="preview-servers-recipe"]', folder) + ".querySelector('button')", frames)


def _approve(leg, frames, what):
    leg.wait_for(f"!!document.querySelector('{POPOVER} [data-slot=\"preview-servers-approval\"]')", 15, what)
    frames.hold(1.2)
    _press_js(leg, f"document.querySelector('{POPOVER} [data-slot=\"preview-servers-approve\"]')", frames)


def _states(leg):
    return leg.eval(f"[...document.querySelectorAll('{SERVER_ROW}')].map(e => e.dataset.serverState)")


def _wait_states(leg, frames, want, timeout=45):
    end = time.monotonic() + timeout
    states = []
    while time.monotonic() < end:
        states = _states(leg)
        if sorted(states) == sorted(want):
            frames.hold(0.6)
            return states
        frames.grab()
        time.sleep(0.25)
    raise TimeoutError(f"[{leg.name}] server states {states}, wanted {want}")


def _server(folder):
    return _row('[data-slot="preview-servers-server"]', folder)


def _row_text(leg, folder):
    return leg.eval(f"({_server(folder)})?.innerText || ''")


def _page_h1(leg):
    return leg.eval("""(async () => { const w = document.querySelector('webview');
        if (!w || !w.executeJavaScript) return '';
        try { return await w.executeJavaScript("document.querySelector('h1')?.innerText || ''") } catch { return '' } })()""") or ""


def _open_url_and_read(leg, frames, folder):
    leg.eval(f"({_server(folder)}).querySelector('[data-slot=\"preview-servers-url\"]').click()")
    frames.hold(0.5)
    end = time.monotonic() + 30
    text = ""
    while time.monotonic() < end:
        text = _page_h1(leg)
        if text:
            break
        frames.grab()
        time.sleep(0.3)
    frames.hold(1.2)
    return text


def _lane_a(leg, frames):
    _open_popover(leg, frames)
    leg.record("lane_a_listing", leg.dom_text(POPOVER) or "")
    _park(leg)
    leg.shot("lane-a-commands")
    _run_recipe(leg, "./", frames)
    _approve(leg, frames, "the frontend approval")
    _wait_states(leg, frames, ["ready"])
    _run_recipe(leg, "api/", frames)
    leg.wait_for(f"!!document.querySelector('{POPOVER} [data-slot=\"preview-servers-approval\"]')", 15, "the api approval")
    frames.hold(1.0)
    leg.record("approval_card", leg.dom_text('[data-slot="preview-servers-approval"]'))
    _park(leg)
    leg.shot("lane-a-approval")
    _approve(leg, frames, "the api approval")
    _wait_states(leg, frames, ["ready", "ready"])
    leg.record("lane_a_servers", leg.dom_text(POPOVER))
    _park(leg)
    leg.shot("lane-a-frontend-and-api-ready")
    leg.record("lane_a_page", _open_url_and_read(leg, frames, "./"))
    _park(leg)
    leg.shot("lane-a-page")


def _lane_b(leg, frames, lane_b):
    _switch_lane(leg, "lane-b", lane_b, frames)
    leg.record("lane_b_cwd", _cwd(leg))
    # The tab keeps lane A's page through the switch; no earlier error comes back.
    leg.record("page_after_switch", _page_h1(leg))
    _ensure_browser(leg, DEAD_DEFAULT)
    _open_popover(leg, frames)
    leg.record("lane_b_before", leg.dom_text(POPOVER) or "")
    _park(leg)
    leg.shot("lane-b-switched")
    _run_recipe(leg, "./", frames)  # approved for the repository: starts at once
    _run_recipe(leg, "api/", frames)
    _run_recipe(leg, "docs/", frames)  # never approved
    _approve(leg, frames, "the docs approval")
    # A server's address is a link only once it is Ready.
    starting_links = f"{POPOVER} [data-server-state=\"starting\"] [data-slot=\"preview-servers-url\"]"
    leg.record("links_while_starting", leg.eval(f"document.querySelectorAll({json.dumps(starting_links)}).length"))
    _wait_states(leg, frames, ["ready", "ready", "failed"], timeout=STUCK_TIMEOUT)
    leg.record("lane_b_failure", leg.dom_text('[data-server-state="failed"]'))
    _park(leg)
    leg.shot("lane-b-ready-and-stuck")
    leg.record("lane_b_page", _open_url_and_read(leg, frames, "./"))
    _park(leg)
    leg.shot("lane-b-page")

    _open_popover(leg, frames)
    before = _row_text(leg, "./")
    restart = f"[...({_server('./')}).querySelectorAll('button')].find(b => b.innerText.trim() === 'Restart')"
    _press_js(leg, restart, frames)
    seen_starting = False
    end = time.monotonic() + 30
    while time.monotonic() < end:
        state = leg.eval(f"({_server('./')})?.dataset.serverState")
        seen_starting = seen_starting or state == "starting"
        if state == "ready" and seen_starting:
            break
        frames.grab()
        time.sleep(0.15)
    frames.hold(0.8)
    leg.record("lane_b_restart", f"saw starting={seen_starting}; before={before!r}; after={_row_text(leg, './')!r}")
    _park(leg)
    leg.shot("lane-b-restarted")

    _press_js(leg, f"document.querySelector('{POPOVER} [data-slot=\"preview-servers-stop-all\"]')", frames)
    leg.wait_for(f"!document.querySelector('{SERVER_ROW}')", 20, "lane B stopped")
    frames.hold(1.0)
    leg.record("lane_b_after_stop_all", leg.dom_text(POPOVER) or "")
    _park(leg)
    leg.shot("lane-b-stopped")


def run(leg):
    lane_a, lane_b = os.environ["RIG_LANE_A"], os.environ["RIG_LANE_B"]
    frames = _Frames(leg)
    _key(leg, "Escape", "Escape", 27)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()
    leg.eval(f"""(async () => {{ const p = await import('/src/store/projects.ts');
        await p.openFolderAsProject({json.dumps(lane_a)}) }})()""")
    leg.wait_for(f"(async () => (await import('/src/store/session.ts')).$currentCwd.get() === {json.dumps(lane_a)})()",
                 20, "the chat in lane A")
    # A reused app keeps the last shoot's Browser tab: close every tab so this one opens fresh.
    leg.eval("""(async () => { const p = await import('/src/store/preview.ts');
        for (const tab of p.$previewTabs.get()) p.closeRightRailTab(tab.id) })()""")
    time.sleep(1)
    _ensure_browser(leg, DEAD_DEFAULT)
    time.sleep(3)
    frames.hold(1.5)
    leg.record("dev_servers_control", bool(leg.eval(f"!!document.querySelector('{TRIGGER}')")))
    leg.record("dead_default_actions", leg.eval("[...document.querySelectorAll('button')].filter(b => "
                                                "b.getBoundingClientRect().width > 0).map(b => b.innerText.trim())"
                                                ".filter(t => /restart|try again/i.test(t)).join(' | ')"))
    _park(leg)
    leg.shot("browser-on-default-port")
    if not leg.records["dev_servers_control"]:
        return

    _lane_a(leg, frames)
    _lane_b(leg, frames, lane_b)

    _switch_lane(leg, "main", lane_a, frames)
    _ensure_browser(leg, DEAD_DEFAULT)
    _open_popover(leg, frames)
    _wait_states(leg, frames, ["ready", "ready"])
    leg.record("lane_a_after_lane_b_stop_all", leg.dom_text(POPOVER))
    _park(leg)
    leg.shot("lane-a-still-running")
    _press_js(leg, f"document.querySelector('{POPOVER} [data-slot=\"preview-servers-stop-all\"]')", frames)
    frames.hold(1.0)
    frames.close()
