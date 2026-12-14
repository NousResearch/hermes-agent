"""Dev servers from the Browser bar: two worktrees of one stack, approval, readiness, a failure, Stop all.

``RIG_LANE_A`` / ``RIG_LANE_B`` are two checkouts (a repo and a linked worktree) of a stack whose
``npm run dev`` serves its folder name on ``$PORT`` (default 4173 in both) and whose ``api/`` server
exits with a log line. Both legs open the Browser on the stack's default address with nothing
listening (main's only server action there is asking the model to restart it). A leg that has the
Dev servers control then runs lane A (approval card first), lane A's page, lane B (already approved
for the repository) plus its failing ``api``, lane B's page, Stop all in lane B, and lane A again.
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
DEAD_DEFAULT = "http://127.0.0.1:4173/"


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


def _set_cwd(leg, path):
    leg.eval(f"(async () => {{ (await import('/src/store/session.ts')).$currentCwd.set({json.dumps(path)}) }})()")


def _park(leg):
    """Move the pointer off the toolbar so no tooltip sits over a shot."""
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=8, y=880)
    time.sleep(0.3)


def _popover_text(leg):
    return leg.dom_text(POPOVER) or ""


def _open_popover(leg, frames):
    if not leg.eval(f"!!document.querySelector('{POPOVER}')"):
        leg.click(selector=TRIGGER)
    leg.wait_for(f"!!document.querySelector('{POPOVER}')", 15, "the Dev servers popover")
    frames.hold(0.8)


def _click_in_popover(leg, label, frames, index=0):
    leg.eval(f"""(() => {{ const b = [...document.querySelectorAll('{POPOVER} button')]
        .filter(e => e.innerText.trim() === {json.dumps(label)})[{index}]; b.scrollIntoView({{block: 'center'}}) }})()""")
    frames.hold(0.4)
    point = leg.eval(f"""(() => {{ const b = [...document.querySelectorAll('{POPOVER} button')]
        .filter(e => e.innerText.trim() === {json.dumps(label)})[{index}]; const r = b.getBoundingClientRect();
        return [r.x + r.width / 2, r.y + r.height / 2] }})()""")
    leg._press(point)
    frames.hold(0.6)


def _wait_states(leg, frames, want, timeout=45):
    end = time.monotonic() + timeout
    states = []
    while time.monotonic() < end:
        states = leg.eval(f"[...document.querySelectorAll('{POPOVER} [data-slot=\"preview-servers-server\"]')]"
                          ".map(e => e.dataset.serverState)")
        if sorted(states) == sorted(want):
            frames.hold(0.6)
            return states
        frames.grab()
        time.sleep(0.25)
    raise TimeoutError(f"[{leg.name}] server states {states}, wanted {want}")


def _open_url_and_read(leg, frames, index=0):
    leg.eval(f"[...document.querySelectorAll('{POPOVER} [data-slot=\"preview-servers-url\"]')][{index}].click()")
    frames.hold(0.5)
    end = time.monotonic() + 30
    text = ""
    while time.monotonic() < end:
        text = leg.eval("""(async () => { const w = document.querySelector('webview');
            if (!w || !w.executeJavaScript) return '';
            try { return await w.executeJavaScript("document.querySelector('h1')?.innerText || ''") } catch { return '' } })()""") or ""
        if text:
            break
        frames.grab()
        time.sleep(0.3)
    frames.hold(1.2)
    return text


def run(leg):
    lane_a, lane_b = os.environ["RIG_LANE_A"], os.environ["RIG_LANE_B"]
    frames = _Frames(leg)
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.assert_redesign_shell()
    _set_cwd(leg, lane_a)
    # A reused app keeps the last shoot's Browser tab: close every tab so this one opens fresh.
    leg.eval("""(async () => { const p = await import('/src/store/preview.ts');
        for (const tab of p.$previewTabs.get()) p.closeRightRailTab(tab.id) })()""")
    time.sleep(1)
    leg.eval(f"""(async () => {{ (await import('/src/store/preview.ts')).openPreview(
        {{ kind: 'url', label: 'Browser', source: {json.dumps(DEAD_DEFAULT)}, url: {json.dumps(DEAD_DEFAULT)} }}) }})()""")
    leg.wait_for("!!document.querySelector('[data-slot=\"preview-browser-bar\"]')", 30, "the Browser bar")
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

    _open_popover(leg, frames)
    leg.record("lane_a_listing", _popover_text(leg))
    _park(leg)
    leg.shot("lane-a-commands")
    _click_in_popover(leg, "Run", frames)
    leg.wait_for(f"!!document.querySelector('{POPOVER} [data-slot=\"preview-servers-approval\"]')", 15, "the approval card")
    frames.hold(1.5)
    leg.record("approval_card", leg.dom_text('[data-slot="preview-servers-approval"]'))
    _park(leg)
    leg.shot("lane-a-approval")
    _click_in_popover(leg, "Approve and run", frames)
    _wait_states(leg, frames, ["ready"])
    leg.record("lane_a_server", leg.dom_text('[data-slot="preview-servers-server"]'))
    _park(leg)
    leg.shot("lane-a-ready")
    leg.record("lane_a_page", _open_url_and_read(leg, frames))
    _park(leg)
    leg.shot("lane-a-page")

    _set_cwd(leg, lane_b)
    _open_popover(leg, frames)
    _click_in_popover(leg, "Run", frames)  # already approved for this repository: starts at once
    _wait_states(leg, frames, ["ready"])
    _click_in_popover(leg, "Run", frames)  # api/: never approved
    leg.wait_for(f"!!document.querySelector('{POPOVER} [data-slot=\"preview-servers-approval\"]')", 15, "the api approval")
    frames.hold(1.0)
    _click_in_popover(leg, "Approve and run", frames)
    _wait_states(leg, frames, ["ready", "failed"])
    leg.record("lane_b_failure", leg.dom_text('[data-server-state="failed"]'))
    _park(leg)
    leg.shot("lane-b-ready-and-failed")
    ready_index = leg.eval(f"[...document.querySelectorAll('{POPOVER} [data-slot=\"preview-servers-server\"]')]"
                           ".findIndex(e => e.dataset.serverState === 'ready')")
    leg.record("lane_b_page", _open_url_and_read(leg, frames, ready_index))
    _park(leg)
    leg.shot("lane-b-page")

    _open_popover(leg, frames)
    _click_in_popover(leg, "Stop all", frames)
    leg.wait_for(f"!document.querySelector('{POPOVER} [data-slot=\"preview-servers-server\"]')", 20, "lane B stopped")
    frames.hold(1.0)
    leg.record("lane_b_after_stop_all", _popover_text(leg))
    _park(leg)
    leg.shot("lane-b-stopped")
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    _set_cwd(leg, lane_a)
    frames.hold(0.5)
    _open_popover(leg, frames)
    _wait_states(leg, frames, ["ready"])
    leg.record("lane_a_after_lane_b_stop_all", leg.dom_text('[data-slot="preview-servers-server"]'))
    _park(leg)
    leg.shot("lane-a-still-running")
    _click_in_popover(leg, "Stop all", frames)
    frames.hold(1.0)
    frames.close()
