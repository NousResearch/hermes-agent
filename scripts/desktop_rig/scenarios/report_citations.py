"""Inline citations and the cited-report reader, on a seeded synthetic chat.

Seed every leg first with a chat titled ``RIG_CHAT`` whose reply cites ``[1][2]`` and ``[3]``
against its own ``## Sources`` list and links a cited report (``sea-ice-briefing.md``) whose
two ``### Findings`` headings share a name, plus a plain note without Sources
(``plain-notes.md``). Then:

    just desktop-rig shoot scripts/desktop_rig/scenarios/report_citations.py --run <id> \\
        --expect "head.citation_links=3" --expect "head.focused_after_tab=2" \\
        --expect "head.requests_during_hover=0" --expect "head.opened_url=https://example.org/water-density" \\
        --expect "head.jumped_heading=findings-1" --expect "head.returned_to=p"

Set ``RIG_FRAMES=1`` to also save a frame sequence per leg (``<run>/shots/frames-<leg>/``)
for a video of the flow.
"""

import base64
import json
import os
import time
from pathlib import Path

CHAT = os.environ.get("RIG_CHAT", "Sea ice citations")
FRAMES = os.environ.get("RIG_FRAMES") == "1"

CURSOR = """(() => {
  if (document.getElementById('rig-cursor')) return true
  const c = document.createElement('div')
  c.id = 'rig-cursor'
  Object.assign(c.style, { position: 'fixed', left: '-40px', top: '-40px', width: '18px', height: '18px',
    borderRadius: '50%', background: 'rgba(255,255,255,.85)', border: '2px solid #111', zIndex: 2147483647,
    pointerEvents: 'none', transform: 'translate(-50%,-50%)', transition: 'left .35s ease, top .35s ease' })
  document.body.appendChild(c)
  return true
})()"""

# The "Open preview" button of the file card naming the file: the smallest ancestor holding one
# such button and the file name.
OPEN_PREVIEW = """[...document.querySelectorAll('[data-message-id] button')]
    .filter(b => b.innerText.trim() === 'Open preview' && b.getBoundingClientRect().width > 0)
    .find(b => { let e = b; while (e && e.querySelectorAll('button').length < 3) {
      if (e.innerText.includes(%r)) return true; e = e.parentElement } return false })"""

RESOURCES = "performance.getEntriesByType('resource').length"
WS_COUNT = """(() => {
  if (!window.__rigWs) {
    window.__rigWs = { sends: 0, methods: [] }
    const send = WebSocket.prototype.send
    WebSocket.prototype.send = function (...args) {
      window.__rigWs.sends += 1
      const m = typeof args[0] === 'string' && args[0].match(/"method":"([^"]+)"/)
      window.__rigWs.methods.push(m ? m[1] : 'other')
      return send.apply(this, args)
    }
  }
  return window.__rigWs.sends
})()"""


class Recorder:
    def __init__(self, leg):
        self.leg = leg
        self.dir = Path(leg.out_dir) / f"frames-{leg.name}"
        self.n = 0
        if FRAMES:
            self.dir.mkdir(parents=True, exist_ok=True)

    def hold(self, seconds: float) -> None:
        """Capture frames for *seconds* (or just wait when frames are off)."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if FRAMES:
                data = self.leg.cdp("Page.captureScreenshot", format="jpeg", quality=88)["data"]
                (self.dir / f"{self.n:05d}.jpg").write_bytes(base64.b64decode(data))
                with open(self.dir / "times.txt", "a", encoding="utf-8") as log:
                    log.write(f"{self.n:05d}.jpg {time.monotonic():.3f}\n")
                self.n += 1
            else:
                time.sleep(0.1)


def snap(leg, name: str) -> None:
    """Full-window still without the video's in-page pointer dot."""
    leg.eval("(() => { const c = document.getElementById('rig-cursor'); if (c) c.style.visibility = 'hidden' })()")
    leg.shot(name)
    leg.eval("(() => { const c = document.getElementById('rig-cursor'); if (c) c.style.visibility = '' })()")


def center(leg, finder: str):
    return leg.eval(f"""(() => {{ const e = {finder}; if (!e) return null; e.scrollIntoView({{block: 'nearest'}});
        const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] }})()""")


def move(leg, rec, point) -> None:
    leg.eval(f"Object.assign(document.getElementById('rig-cursor').style, {{left: '{point[0]}px', top: '{point[1]}px'}})")
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=point[0], y=point[1])
    rec.hold(0.5)


def press(leg, rec, finder: str) -> None:
    point = center(leg, finder)
    if point is None:
        raise RuntimeError(f"[{leg.name}] nothing to click for {finder}")
    move(leg, rec, point)
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)
    rec.hold(0.8)


def key(leg, name: str, code: int, shift: bool = False) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=name, code=name, windowsVirtualKeyCode=code,
                modifiers=8 if shift else 0)


def citations_in_reply(leg, rec) -> None:
    links = "[...document.querySelectorAll('[data-slot=\"citation-link\"]')]"
    count = leg.eval(f"{links}.length")
    leg.record("citation_links", count)
    leg.record("reply_marker_text", leg.eval("""(() => {
      const p = [...document.querySelectorAll('[data-message-id] p')].find(e => e.innerText.includes('Sea ice floats'))
      return p ? p.innerText : null })()"""))
    snap(leg, "reply")
    if not count:
        return

    # Hover the second marker: the card comes from the Sources list, so no request may start.
    # Control: the same window with the pointer parked, since the app's socket talks on its own.
    before = (leg.eval(RESOURCES), leg.eval(WS_COUNT))
    rec.hold(1.7)
    leg.record("ws_sends_idle_control", leg.eval(WS_COUNT) - before[1])
    leg.record("ws_methods_idle_control", leg.eval(f"window.__rigWs.methods.slice({before[1]})"))
    before = (leg.eval(RESOURCES), leg.eval(WS_COUNT))
    move(leg, rec, center(leg, f"{links}[1]"))
    rec.hold(1.2)
    leg.record("hover_card", leg.dom_text("[data-slot='citation-card']"))
    leg.record("requests_during_hover", leg.eval(RESOURCES) - before[0])
    leg.record("ws_sends_during_hover", leg.eval(WS_COUNT) - before[1])
    leg.record("ws_methods_during_hover", leg.eval(f"window.__rigWs.methods.slice({before[1]})"))
    snap(leg, "hover-card")
    move(leg, rec, [40, 40])
    rec.hold(0.6)

    # Keyboard: put the caret at the start of the sentence, Tab to [1], Tab to [2], Enter opens it.
    start = leg.eval("""(() => { const p = [...document.querySelectorAll('[data-message-id] p')]
        .find(e => e.innerText.startsWith('Sea ice floats'));
      const r = document.createRange(); r.setStart(p.firstChild, 0); r.setEnd(p.firstChild, 3);
      const b = r.getBoundingClientRect(); return [b.x + 2, b.y + b.height / 2] })()""")
    move(leg, rec, start)
    for kind in ("mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=start[0], y=start[1], button="left", clickCount=1)
    move(leg, rec, [40, 40])
    for _ in range(2):
        key(leg, "Tab", 9)
        rec.hold(0.9)
    leg.record("focused_after_tab", leg.eval("document.activeElement?.dataset?.citationId ?? null"))
    leg.record("focus_card", leg.dom_text("[data-slot='citation-card']"))
    snap(leg, "keyboard-focus")
    key(leg, "Enter", 13)
    rec.hold(2.5)
    leg.record("opened_url", leg.eval("""(async () => { const s = await import('/src/store/preview.ts');
        const json = JSON.stringify(s.$previewTabs.get()); const want = 'https://example.org/water-density';
        const hit = json.includes(want) ? [want] : null;
        return hit ? hit[0] : null })()"""))
    snap(leg, "keyboard-opened")


def report_reader(leg, rec) -> None:
    press(leg, rec, OPEN_PREVIEW % "sea-ice-briefing.md")
    leg.wait_text("Sea ice briefing", 30)
    rec.hold(1.5)
    leg.record("reader_present", leg.eval("!!document.querySelector('[data-slot=\"report-reader\"]')"))
    snap(leg, "report-open")
    toggle = "document.querySelector('[data-slot=\"report-outline-toggle\"]')"
    if not leg.eval(f"!!{toggle}"):
        return
    leg.record("outline_folded_in_narrow_pane", leg.eval(f"{toggle}.getAttribute('aria-expanded') === 'false'"))
    if leg.eval(f"{toggle}.getAttribute('aria-expanded') === 'false'"):
        press(leg, rec, toggle)
        rec.hold(0.8)
        snap(leg, "outline-expanded")

    findings = """[...document.querySelectorAll('[data-slot="report-outline"] button')]
        .filter(b => b.innerText.trim() === 'Findings')[%d]"""
    reads = """Object.fromEntries([...document.querySelectorAll('[data-slot="report-evidence"] [data-citation-id]')]
        .map(e => [e.dataset.citationId, [...e.querySelectorAll('[data-slot="report-retrievals"]')]
          .map(r => [...r.querySelectorAll('[data-retrieval-status]')].map(c => c.dataset.retrievalStatus
            + (c.dataset.quoteFound ? '+quote' : '')).join(',') || r.dataset.state || '')]))"""
    # First Findings cites [1], whose page read failed in this chat.
    press(leg, rec, findings % 0)
    rec.hold(1.0)
    leg.record("first_evidence_reads", leg.eval(reads))
    snap(leg, "evidence-failed-read")
    press(leg, rec, findings % 1)
    rec.hold(1.0)
    leg.record("jumped_heading", leg.eval("document.activeElement?.id ?? null"))
    leg.record("evidence_ids", leg.eval("""[...document.querySelectorAll('[data-slot="report-evidence"] [data-citation-id]')]
        .map(e => e.dataset.citationId)"""))
    leg.record("evidence_reads", leg.eval(reads))
    snap(leg, "outline-jump")

    # Scroll the report away, then return to the exact paragraph citing source 3.
    leg.eval("document.querySelector('[data-slot=\"report-reader\"] > div > div').scrollTop = 0")
    rec.hold(0.8)
    press(leg, rec, """document.querySelector('[data-slot="report-evidence"] [data-citation-id="3"] [data-slot="report-cited-paragraph"]')""")
    rec.hold(1.2)
    leg.record("returned_to", leg.eval("document.activeElement?.tagName?.toLowerCase() ?? null"))
    leg.record("returned_text", leg.eval("document.activeElement?.innerText?.slice(0, 80) ?? null"))
    snap(leg, "back-to-paragraph")


def plain_note(leg, rec) -> None:
    press(leg, rec, OPEN_PREVIEW % "plain-notes.md")
    leg.wait_text("A note with no Sources list", 30)
    rec.hold(1.5)
    visible = "[...document.querySelectorAll(%r)].filter(e => e.checkVisibility({ visibilityProperty: true, opacityProperty: true }) && e.innerText.trim())"
    leg.record("plain_note_heading", leg.eval(f"{visible % '[data-preview-markdown] h1'}.map(e => e.innerText)"))
    leg.record("plain_note_reader", leg.eval(f"{visible % '[data-slot=report-outline]'}.length"))
    snap(leg, "plain-note")


def fresh_window(leg) -> None:
    """Reload (picks up the leg's current code) and close preview tabs an earlier shoot left open."""
    leg.eval("window.__rigStale = true")
    leg.eval("setTimeout(() => location.reload(), 50)")
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            if leg.eval("window.__rigStale !== true && !!document.querySelector('[data-slot=\"global-nav\"]')"):
                break
        except RuntimeError:
            pass
        time.sleep(0.5)
    time.sleep(4)
    leg.eval("""(async () => { const s = await import('/src/store/preview.ts');
        for (const t of s.$previewTabs.get()) s.closeRightRailTab(t.id); return s.$previewTabs.get().length })()""")


def run(leg):
    leg.switch_machine(None)
    fresh_window(leg)
    leg.goto("/")
    leg.dismiss_first_run()
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.eval(CURSOR)
    leg.eval(WS_COUNT)
    rec = Recorder(leg)
    leg.click(CHAT, timeout=60)
    leg.wait_text("Salt also lowers", 60)
    rec.hold(1.5)
    citations_in_reply(leg, rec)
    report_reader(leg, rec)
    plain_note(leg, rec)
    rec.hold(1.0)
    if FRAMES:
        leg.record("frames", json.dumps({"dir": str(rec.dir), "count": rec.n}))
