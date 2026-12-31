"""Reopen a chat with diagrams, then switch the theme, and check the text below never moves.

The fake model answers ``[[diagrams: N]]`` with N Mermaid flowcharts, each followed by an
"After diagram K." line. Every frame is sampled while (1) another chat is opened and this one is
reopened, (2) the app switches between light and dark, and (3) a second chat is reopened after the
theme changed while it was closed:

- ``*_source_frames``: frames that showed a finished diagram as its raw source;
- ``*_jump``: how far (px) the last line moved within the chat (the pane itself still settles for a
  frame when any chat opens, so the position on screen is not the diagrams' doing);
- ``*_diagrams``: diagrams on screen at the end;
- ``*_repainted``: whether the drawing changed colours, so a switch that did nothing cannot pass.

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/diagram_steady.py \\
        --expect "head.reopen_source_frames=0" --expect "head.reopen_jump=0" \\
        --expect "head.theme_repainted=True" --expect "head.theme_source_frames=0" --expect "head.theme_jump=0" \\
        --expect "head.closed_repainted=True" --expect "head.closed_source_frames=0" --expect "head.closed_jump=0"
"""

import time

from scripts.desktop_rig.scenarios.stream_follow import key, send, settle

COUNT = 3
VIEWPORT = "document.querySelector('[data-slot=\"aui_thread-viewport\"]')"
DRAWN = f"{VIEWPORT}?.querySelectorAll('img[alt=\"Mermaid diagram\"]').length ?? 0"
DRAWING = f"{VIEWPORT}?.querySelector('img[alt=\"Mermaid diagram\"]')?.src ?? ''"
SAMPLE = f"""(() => {{
  const run = window.__steady = {{ on: true, frames: [] }}
  const tick = () => {{
    const v = {VIEWPORT}
    const line = v && [...v.querySelectorAll('p')].find(p => p.textContent.trim() === 'After diagram {COUNT}.')
    if (line) {{
      const source = [...v.querySelectorAll('pre')].filter(p => p.textContent.includes('flowchart TD')).length
      run.frames.push([Math.round(line.getBoundingClientRect().top + v.scrollTop), source])
    }}
    if (run.on) requestAnimationFrame(tick)
  }}
  requestAnimationFrame(tick)
  return true
}})()"""


def report(leg, name, before=None):
    frames = leg.eval("(() => { window.__steady.on = false; return window.__steady.frames })()")
    tops = [top for top, _ in frames]
    leg.record(f"{name}_frames", len(frames))
    leg.record(f"{name}_source_frames", sum(1 for _, source in frames if source))
    leg.record(f"{name}_jump", max(tops) - min(tops) if tops else None)
    leg.record(f"{name}_diagrams", leg.eval(DRAWN))
    if before is not None:
        leg.record(f"{name}_repainted", leg.eval(DRAWING) != before)


def scheme(leg, value):
    leg.cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": value}])


def draw_chat(leg, title):
    """A new chat with ``COUNT`` finished diagrams; its route."""
    leg.goto("/")
    settle(leg, 2)
    send(leg, f"{title} [[diagrams: {COUNT}]]")
    leg.wait_for(f"({DRAWN}) === {COUNT}", 90, "the diagrams")
    settle(leg, 3)
    return leg.eval("location.hash.replace(/^#/, '')")


def reopen(leg, chat):
    leg.eval(SAMPLE)
    leg.goto(chat)
    leg.wait_text(f"After diagram {COUNT}.", 60)
    settle(leg, 4)


def run(leg):
    token = f"r{int(time.time())}"
    leg.switch_machine(None)
    scheme(leg, "light")  # a host in dark mode would make the first switch below a no-op
    leg.goto("/")
    for _ in range(3):
        try:
            leg.dismiss_first_run()
            break
        except RuntimeError:
            settle(leg, 2)
    key(leg, "Escape", "Escape", 27)

    chat = draw_chat(leg, f"{token} chart")
    leg.shot("1-drawn")
    leg.goto("/")
    settle(leg, 3)
    reopen(leg, chat)
    report(leg, "reopen")
    leg.shot("2-reopened")

    for value, name in (("dark", "theme"), ("light", "theme_back")):
        before = leg.eval(DRAWING)
        leg.eval(SAMPLE)
        scheme(leg, value)
        settle(leg, 3)
        report(leg, name, before)
        leg.shot(f"3-{value}")

    # The theme changes while the chat is closed: nothing has drawn it in the new one yet.
    chat = draw_chat(leg, f"{token} later")
    before = leg.eval(DRAWING)
    leg.goto("/")
    scheme(leg, "dark")
    settle(leg, 3)
    reopen(leg, chat)
    report(leg, "closed", before)
    leg.shot("4-reopened-dark")
    scheme(leg, "light")
