"""Reopen a chat with diagrams, then switch the theme, and check the text below never moves.

The fake model answers ``[[diagrams: N]]`` with N Mermaid flowcharts, each followed by an
"After diagram K." line. Every frame is sampled while (1) another chat is opened and this one is
reopened, and (2) the app switches between light and dark:

- ``*_source_frames``: frames that showed a finished diagram as its raw source;
- ``*_jump``: how far (px) the last line moved on screen;
- ``*_diagrams``: diagrams on screen at the end.

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/diagram_steady.py \\
        --expect "head.reopen_source_frames=0" --expect "head.reopen_jump=0" \\
        --expect "head.theme_source_frames=0" --expect "head.theme_jump=0"
"""

import time

from scripts.desktop_rig.scenarios.stream_follow import key, send, settle

COUNT = 3
VIEWPORT = "document.querySelector('[data-slot=\"aui_thread-viewport\"]')"
DRAWN = f"{VIEWPORT}?.querySelectorAll('img[alt=\"Mermaid diagram\"]').length ?? 0"
SAMPLE = f"""(() => {{
  const run = window.__steady = {{ on: true, frames: [] }}
  const tick = () => {{
    const v = {VIEWPORT}
    const line = v && [...v.querySelectorAll('p')].find(p => p.textContent.trim() === 'After diagram {COUNT}.')
    if (line) {{
      const source = [...v.querySelectorAll('pre')].filter(p => p.textContent.includes('flowchart TD')).length
      run.frames.push([Math.round(line.getBoundingClientRect().top), source])
    }}
    if (run.on) requestAnimationFrame(tick)
  }}
  requestAnimationFrame(tick)
  return true
}})()"""


def report(leg, name):
    frames = leg.eval("(() => { window.__steady.on = false; return window.__steady.frames })()")
    tops = [top for top, _ in frames]
    leg.record(f"{name}_frames", len(frames))
    leg.record(f"{name}_source_frames", sum(1 for _, source in frames if source))
    leg.record(f"{name}_jump", max(tops) - min(tops) if tops else None)
    leg.record(f"{name}_diagrams", leg.eval(DRAWN))


def run(leg):
    token = f"r{int(time.time())}"
    leg.switch_machine(None)
    leg.goto("/")
    for _ in range(3):
        try:
            leg.dismiss_first_run()
            break
        except RuntimeError:
            settle(leg, 2)
    key(leg, "Escape", "Escape", 27)

    send(leg, f"{token} chart [[diagrams: {COUNT}]]")
    leg.wait_for(f"({DRAWN}) === {COUNT}", 90, "the diagrams")
    settle(leg, 3)
    chat = leg.eval("location.hash.replace(/^#/, '')")
    leg.shot("1-drawn")

    leg.goto("/")
    settle(leg, 3)
    leg.eval(SAMPLE)
    leg.goto(chat)
    leg.wait_text(f"After diagram {COUNT}.", 60)
    settle(leg, 4)
    report(leg, "reopen")
    leg.shot("2-reopened")

    for scheme in ("dark", "light"):
        leg.eval(SAMPLE)
        leg.cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": scheme}])
        settle(leg, 3)
        report(leg, "theme" if scheme == "dark" else "theme_back")
        leg.shot(f"3-{scheme}")
