"""Snapshot right after a change in a kept app that saves entries (DEV-059 follow-up).

A stateful kept app's page changes are written 400 ms after they happen; the Snapshot reads the
saved entries from disk. The scenario keeps a page with two buttons, presses "Add note" in the
page with a real mouse click and presses Snapshot straight after (inside the 400 ms), then does
the same with "Add huge note", whose entry is over the backend's 1 MB limit, so its save fails:

    just desktop-rig shoot scripts/desktop_rig/scenarios/kept_app_snapshot_flush.py \\
        --expect "flushhead.fresh_entries=2" --expect "flushhead.refused_dialog=0" \\
        --expect "flushhead.refused_told=True"

``fresh_entries`` is the entry count the snapshot dialog reports; ``refused_dialog`` counts
snapshot dialogs opened while the latest change could not be saved.
"""

import importlib.util
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location("desktop_rig_keep_as_app", Path(__file__).with_name("keep_as_app.py"))
assert _spec and _spec.loader
_keep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_keep)
click_button, open_card, saved, send, visible = (
    _keep.click_button, _keep.open_card, _keep.saved, _keep.send, _keep.visible)

# The page's <title> names the preview frame open_card waits for.
NOTES = """<!doctype html><html><head><meta charset="utf-8"><title>Reading tracker</title>
<style>body{margin:0;font-family:system-ui,sans-serif;color:#1d2433;padding:96px 24px 0}
button{position:fixed;top:16px;height:56px;width:200px;font-size:16px}
#add{left:16px} #huge{left:232px} li{margin:4px 0}</style></head><body>
<button id="add">Add note</button><button id="huge">Add huge note</button>
<h1>Reading notes</h1><ul id="list"></ul>
<script>
const list = document.getElementById('list')
const draw = () => { list.innerHTML = ''
  for (let i = 0; i < localStorage.length; i++) { const k = localStorage.key(i)
    const li = document.createElement('li'); li.textContent = k + ' (' + localStorage.getItem(k).length + ' chars)'
    list.append(li) } }
if (!localStorage.getItem('first')) localStorage.setItem('first', 'Dune, chapter 1')
document.getElementById('add').onclick = () => { localStorage.setItem('note-' + localStorage.length, 'Chapter ' + localStorage.length); draw() }
document.getElementById('huge').onclick = () => { localStorage.setItem('huge', 'x'.repeat(1100000)); draw() }
draw()
</script></body></html>"""

TOAST = "[...document.querySelectorAll('[role=\"status\"],[role=\"alert\"],[data-sonner-toast]')].map(e => e.innerText).join(' | ')"


def reply(page: str) -> str:
    return f"Here are your reading notes:\n\n```html\n{page}\n```\n"


def press_in_page(leg, offset_x: int) -> None:
    """A real mouse click on one of the page's fixed buttons (the frame is cross-origin)."""
    x, y = leg.eval("""(() => { const r = document.querySelector('[data-slot="kept-app-view"] iframe')
        .getBoundingClientRect(); return [r.x, r.y] })()""")
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=x + offset_x, y=y + 44, button="left", clickCount=1)


def snapshot_now(leg) -> None:
    """Press Snapshot 150 ms after the page change: a quick hand, still inside the 400 ms delay.
    (A press before the page's message has even reached the window cannot be waited for.)"""
    leg.hold(0.15)
    leg.eval("document.querySelector('[data-slot=\"kept-app-snapshot\"]').click()")


def dialog_count(leg) -> int:
    return leg.eval("document.querySelectorAll('[data-slot=\"kept-app-snapshot-panel\"]').length")


def run(leg):
    try:
        _drive(leg)
    finally:
        (leg.out_dir.parent / "reply.txt").unlink(missing_ok=True)


def _drive(leg) -> None:
    (leg.out_dir.parent / "reply.txt").write_text(reply(NOTES), encoding="utf-8")
    leg.goto("/")
    leg.dismiss_first_run()
    send(leg, f"Make me reading notes r{int(time.time())}")
    open_card(leg, 1)
    leg.click(selector='[data-slot="keep-as-app"]')
    leg.wait_for(visible('[data-slot="keep-app-form"]'), 30, "the Keep as app dialog")
    click_button(leg, "Keep app", "document.querySelector('[role=\"dialog\"]')")  # saves entries by default
    leg.wait_text("App kept", 30)

    leg.goto("/artifacts?tab=apps")
    leg.wait_for(visible('[data-slot="kept-apps"] [data-app-id]'), 60, "the kept app in Library")
    leg.eval("document.querySelector('[data-slot=\"kept-apps\"] [data-app-id]').click()")
    leg.wait_for(visible('[data-slot="kept-app-view"] iframe'), 30, "the kept app")
    leg.hold(2.5)  # the page's first entry is saved
    leg.record("entries_before", sorted(saved(leg)))

    # Change, then Snapshot inside the 400 ms save delay.
    press_in_page(leg, 116)
    snapshot_now(leg)
    leg.wait_for(visible('[data-slot="kept-app-snapshot-panel"]'), 30, "the snapshot dialog")
    leg.hold(1.0)
    panel = leg.eval("document.querySelector('[data-slot=\"kept-app-snapshot-panel\"]').innerText")
    leg.record("fresh_panel", panel)
    leg.record("fresh_entries", int(panel.rsplit("·", 1)[-1].split()[0]))
    leg.record("dialog_text", leg.eval("document.querySelector('[role=\"dialog\"]').innerText"))
    leg.record("entries_on_disk", sorted(saved(leg)))
    leg.shot("snapshot-after-change")
    click_button(leg, "Cancel", "document.querySelector('[role=\"dialog\"]')")
    leg.hold(1.5)

    # A change the backend refuses (over 1 MB), then Snapshot straight after.
    press_in_page(leg, 332)
    snapshot_now(leg)
    leg.hold(4.0)
    leg.record("refused_dialog", dialog_count(leg))
    leg.record("refused_toasts", leg.eval(TOAST))
    leg.record("refused_told", leg.eval("document.body.innerText.includes('Snapshot not taken')"))
    leg.record("refused_entries_on_disk", sorted(saved(leg)))
    leg.shot("snapshot-after-refused-save")
    if dialog_count(leg):
        click_button(leg, "Cancel", "document.querySelector('[role=\"dialog\"]')")
    leg.hold(1.0)
    leg.record("snapshot_enabled", leg.eval(
        "!document.querySelector('[data-slot=\"kept-app-snapshot\"]').disabled"))
