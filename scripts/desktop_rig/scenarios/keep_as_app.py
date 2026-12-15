"""Keep a generated tracker as an app, use it, reopen it after a reload, update its page (DEV-058).

The fake model answers with a reading-tracker page (``reply.txt``). The scenario sends a prompt,
opens the page's card in the preview pane and records whether the leg offers Keep as app. Where
it does, it keeps the page with saved entries and internet declined, adds a book inside the app,
reloads the renderer and restarts the leg's gateway, reopens the app from Library → Apps, then
lets the model restyle the page and updates the kept app. The tracker writes whether its probe
fetch was refused by policy into its own entries, so ``data.json`` on disk is the readback:

    just desktop-rig shoot scripts/desktop_rig/scenarios/keep_as_app.py \\
        --expect "keepbase.keep_button=False" --expect "keephead.keep_button=True" \\
        --expect "keephead.books_after_update=['Dune']" --expect "keephead.network=blocked"

``KEEP_APP_VIDEO=<dir>`` records each leg's page into ``<dir>/<leg>/``.
"""

import json
import os
import signal
import time
from pathlib import Path

TRACKER = """<!doctype html><html><head><meta charset="utf-8"><title>Reading tracker</title>
<style>
body{{margin:0;font-family:system-ui,sans-serif;background:{bg};color:#1d2433}}
header{{padding:18px 24px;background:{head};color:#fff}} h1{{margin:0;font-size:22px}}
#add{{position:absolute;top:84px;left:24px;width:280px;height:30px;font-size:15px;padding:0 8px}}
ul{{margin:0;padding:120px 24px 0;list-style:none}} li{{padding:8px 0;border-bottom:1px solid #d7dbe3;font-size:16px}}
#net{{position:absolute;right:24px;top:90px;font-size:12px;color:#5b6478}}
</style></head><body>
<header><h1>Reading tracker</h1><div>{tagline}</div></header>
<input id="add" placeholder="Add a book and press Enter" autofocus>
<span id="net"></span><ul id="list"></ul>
<script>
const list = document.getElementById('list')
const books = () => JSON.parse(localStorage.getItem('books') || '[]')
function draw() {{ list.innerHTML = ''; for (const b of books()) {{ const li = document.createElement('li'); li.textContent = b; list.append(li) }} }}
document.getElementById('add').addEventListener('keydown', e => {{
  if (e.key !== 'Enter' || !e.target.value.trim()) return
  localStorage.setItem('books', JSON.stringify([...books(), e.target.value.trim()])); e.target.value = ''; draw() }})
document.addEventListener('securitypolicyviolation', () => {{ localStorage.setItem('network', 'blocked'); net.textContent = 'internet: blocked by the app policy' }})
fetch('http://127.0.0.1:9/').then(() => {{ localStorage.setItem('network', 'reached'); net.textContent = 'internet: reached' }}, () => {{}})
draw()
</script></body></html>"""

RETRY = '[data-slot="kept-apps-error"] button'
V1 = TRACKER.format(bg="#ffffff", head="#3d4a63", tagline="Books I am reading")
# The update arrives with a commented-out <head> ahead of the real one: the offline policy and the
# storage stand-in must still be in force before its scripts run (they record under network_v2).
V2 = "<!doctype html><!-- <head> -->" + TRACKER.format(
    bg="#f3f7ff", head="#2f6fd6", tagline="Books I am reading, now in blue"
).removeprefix("<!doctype html>").replace("setItem('network'", "setItem('network_v2'")


def reply(page: str) -> str:
    return f"Here is your reading tracker:\n\n```html\n{page}\n```\n"


def send(leg, text: str) -> None:
    leg.click(selector='[contenteditable="true"]')
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def visible(selector: str) -> str:
    return f"""[...document.querySelectorAll({json.dumps(selector)})].some(e => e.getBoundingClientRect().width > 0)"""


def click_button(leg, text: str, scope: str = "document") -> None:
    leg.wait_for(f"""[...{scope}.querySelectorAll('button')].some(b => b.innerText.trim() === {json.dumps(text)}
        && b.getBoundingClientRect().width > 0)""", 30, f"the {text} button")
    leg.eval(f"""[...{scope}.querySelectorAll('button')].find(b => b.innerText.trim() === {json.dumps(text)}
        && b.getBoundingClientRect().width > 0).click()""")


def open_card(leg, count: int) -> None:
    leg.wait_for(f"document.querySelectorAll('[data-slot=\"aui_artifact-card\"]').length >= {count}", 90,
                 "the tracker's card")
    leg.hold(1.0)
    x, y = leg.eval("""(() => { const c = [...document.querySelectorAll('[data-slot="aui_artifact-card"]')].pop();
        c.scrollIntoView({block: 'center'}); const r = c.getBoundingClientRect(); return [r.x + 40, r.y + r.height / 2] })()""")
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)
    leg.wait_for("[...document.querySelectorAll('iframe')].some(f => (f.title || '').includes('Reading tracker'))",
                 30, "the preview frame")


def type_in_app(leg, text: str) -> None:
    """Type into the kept app's input through real input events (its frame is cross-origin)."""
    rect = leg.eval("""(() => { const f = document.querySelector('[data-slot="kept-app-view"] iframe');
        const r = f.getBoundingClientRect(); return [r.x, r.y] })()""")
    x, y = rect[0] + 60, rect[1] + 99
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)
    leg.cdp("Input.insertText", text=text)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def app_files(leg) -> list[Path]:
    home = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "apps"
    return sorted(home.glob("*/app.json"))


def saved(leg) -> dict:
    files = app_files(leg)
    data = files[-1].parent / "data.json" if files else None
    return json.loads(data.read_text(encoding="utf-8-sig")) if data and data.exists() else {}


def open_from_library(leg) -> None:
    leg.goto("/artifacts?tab=apps")
    deadline = time.monotonic() + 90
    while not leg.eval(visible('[data-slot="kept-apps"] [data-app-id]')):
        if time.monotonic() > deadline:
            raise TimeoutError(f"[{leg.name}] the Apps list never listed the kept app")
        # A list read the restarting gateway refused shows Retry: press it like a user would.
        if leg.eval(visible(RETRY)):
            leg.record("retried_list", True)
            leg.eval(f"document.querySelector({json.dumps(RETRY)}).click()")
        leg.hold(1.5)
    leg.hold(1.0)
    leg.shot("library-apps")
    leg.eval("document.querySelector('[data-slot=\"kept-apps\"] [data-app-id]').click()")
    leg.wait_for(visible('[data-slot="kept-app-view"] iframe'), 30, "the kept app")
    leg.hold(2.0)


def restart_gateway(leg) -> None:
    pid_file = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "gateway.pid"
    pid = json.loads(pid_file.read_text(encoding="utf-8-sig"))["pid"]
    os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    leg.record("gateway_killed", pid)


def reload(leg) -> None:
    leg.eval("window.__keepAppMarker = 1")
    leg.cdp("Page.reload")
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            if not leg.eval("window.__keepAppMarker === 1"):
                break
        except RuntimeError:
            pass
        time.sleep(0.5)
    # The boot splash covers an already-rendered shell until the restarted gateway answers.
    time.sleep(4)
    leg.dismiss_first_run()


def run(leg):
    video = os.environ.get("KEEP_APP_VIDEO")
    if video:
        leg.start_video(Path(video) / leg.name)
    try:
        _drive(leg)
    finally:
        (leg.out_dir.parent / "reply.txt").unlink(missing_ok=True)
        if video:
            leg.record("video_frames", str(leg.stop_video()))


def _drive(leg) -> None:
    tag = f"r{int(time.time())}"
    (leg.out_dir.parent / "reply.txt").write_text(reply(V1), encoding="utf-8")
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.goto("/")
    leg.dismiss_first_run()
    send(leg, f"Make me a reading tracker {tag}")
    open_card(leg, 1)
    leg.wait_for("location.hash.length > 3 && !location.hash.startsWith('#/?')", 30, "the chat's own route")
    chat = leg.eval("location.hash")
    leg.hold(2.0)
    has_keep = bool(leg.eval(visible('[data-slot="keep-as-app"]')))
    leg.record("keep_button", has_keep)
    leg.shot("preview")
    if not has_keep:
        return

    leg.click(selector='[data-slot="keep-as-app"]')
    leg.wait_for(visible('[data-slot="keep-app-form"]'), 30, "the Keep as app dialog")
    leg.record("dialog_network_default", leg.eval(
        "document.querySelector('[data-slot=\"keep-app-network\"] [role=\"checkbox\"]').getAttribute('aria-checked')"))
    leg.hold(1.0)
    leg.shot("keep-dialog")
    click_button(leg, "Keep app", "document.querySelector('[role=\"dialog\"]')")
    leg.wait_text("App kept", 30)
    leg.hold(1.5)
    leg.shot("kept-toast")
    leg.record("app_dirs", len(app_files(leg)))

    open_from_library(leg)
    # The kept page runs scripts only: no same-origin, popups, forms or top navigation.
    leg.record("frame_sandbox", leg.eval(
        "document.querySelector('[data-slot=\"kept-app-view\"] iframe').getAttribute('sandbox')"))
    type_in_app(leg, "Dune")
    leg.hold(2.0)
    leg.shot("app-with-entry")
    leg.record("books_saved", json.loads(saved(leg).get("books", "[]")))
    leg.record("network", saved(leg).get("network", "none"))

    restart_gateway(leg)
    reload(leg)
    open_from_library(leg)
    leg.shot("reopened-after-restart")
    leg.record("books_after_restart", json.loads(saved(leg).get("books", "[]")))

    (leg.out_dir.parent / "reply.txt").write_text(reply(V2), encoding="utf-8")
    leg.eval(f"location.hash = {json.dumps(chat)}")
    leg.wait_for(visible('[data-slot="aui_artifact-card"]'), 60, "the chat's tracker card")
    leg.hold(1.0)
    send(leg, f"Make the header blue {tag}")
    open_card(leg, 2)
    leg.wait_for("""[...document.querySelectorAll('[data-slot="keep-as-app"]')].some(b => b.innerText.includes('Update app'))""",
                 30, "Update app on the new version")
    leg.click(selector='[data-slot="keep-as-app"]')
    leg.wait_for(visible('[data-slot="keep-app-form"]'), 30, "the Update dialog")
    leg.hold(1.0)
    leg.shot("update-dialog")
    click_button(leg, "Update app", "document.querySelector('[role=\"dialog\"]')")
    leg.wait_text("App kept", 30)
    open_from_library(leg)
    leg.shot("updated-app")
    meta = json.loads(app_files(leg)[-1].read_text(encoding="utf-8-sig"))
    leg.record("revision", meta["revision"])
    leg.record("books_after_update", json.loads(saved(leg).get("books", "[]")))
    leg.hold(2.0)
    leg.record("network_after_update", saved(leg).get("network_v2", "none"))
