"""Does a long reply keep its first line on screen, with "Keep the start of replies in view" on?

Turns the setting on with a real click (a build without it keeps following), then sends:

* ``long``: a reply far taller than the chat, streamed line by line
* ``jump``: the same, sent from the start of that reply, pressing the jump button halfway
* ``back``: the same, looking further up while the reply is short and coming back once it is tall
* ``work``: notes and commands first, then a long answer in one piece

``first`` is where the reply's first line sits in the chat (0 = the chat's top edge, negative = scrolled
off), ``left`` how much text is below the view, each as sampled while the reply grew:

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/reply_start.py \\
        --expect "head.long_start_visible=True" --expect "head.jump_follows=True"
"""

import json
import time
from itertools import pairwise

BUSY = "(async () => (await import('/src/store/session.ts')).$busy.get())()"
STATE = """(() => {
  const v = [...document.querySelectorAll('[data-slot="aui_thread-viewport"]')].find(e => e.getClientRects().length);
  const group = v && [...v.querySelectorAll('[data-slot="aui_response-group"]')].at(-1);
  const text = group && [...group.querySelectorAll('[data-reply-content]')].at(-1);
  if (!text) return null;
  const top = v.getBoundingClientRect().top;
  return { first: Math.round(text.getBoundingClientRect().top - top), left: Math.round(v.scrollHeight - v.clientHeight - v.scrollTop),
           top: Math.round(v.scrollTop), tall: text.getBoundingClientRect().height > v.clientHeight, chars: text.innerText.length } })()"""
ANSWER = "## Release report\\n\\n" + "\\n\\n".join(
    f"**Check {n}.** This part of the build was compared with the last release, line by line, and nothing in it changed in a way"
    " that a user would notice. The timings are within a second of the previous run." for n in range(1, 25))


def _send(leg, prompt: str, steps: str | None = None) -> None:
    if steps:
        script = leg.out_dir.parent / "steps.json"
        known = json.loads(script.read_text(encoding="utf-8-sig")) if script.exists() else {}
        script.write_text(json.dumps({**known, prompt: steps}), encoding="utf-8")
    leg.click(selector='[data-slot="composer-rich-input"]', timeout=60)
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="a", code="KeyA", modifiers=2, commands=["selectAll"])
    leg.cdp("Input.insertText", text=prompt)
    time.sleep(0.6)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)
    leg.wait_for(BUSY, 30, "the turn to start")


def _watch(leg, name: str, act=None) -> list[dict]:
    """Sample the reply until the turn ends; *act* runs once, when the reply is already taller than the view."""
    seen: list[dict] = []
    while leg.eval(BUSY):
        now = leg.eval(STATE)
        if now and (not seen or now != seen[-1]):
            seen.append(now)
        if act and now and now["tall"]:
            act()
            act = None
        time.sleep(0.15)
    time.sleep(1.5)
    seen.append(leg.eval(STATE))
    leg.record(name, seen[:: max(1, len(seen) // 14)] + seen[-1:])
    leg.shot(name)
    return seen


def _jump(leg) -> None:
    leg.eval("[...document.querySelectorAll('button')]"
             ".find(e => /bottom|latest|below/i.test(e.getAttribute('aria-label') || e.innerText))?.click()")


def _turn_on(leg) -> None:
    leg.goto("/settings?tab=config:appearance&subpage=chat-display")
    leg.dismiss_first_run()
    leg.wait_for("document.querySelectorAll('[role=switch]').length > 2", 60, "the settings rows")
    time.sleep(1)
    row = "document.querySelector('[id$=keep-reply-start]')"
    leg.record("has_setting", bool(leg.eval(f"!!{row}")))
    if leg.eval(f"!!{row}"):
        leg.eval(f"(() => {{ const r = {row}; r.scrollIntoView({{block: 'center'}}); r.querySelector('[role=switch]').dataset.rig = ''; return 1 }})()")
        time.sleep(0.5)
        if leg.eval("document.querySelector('[data-rig]').getAttribute('aria-checked')") == "false":
            leg.click(selector="[data-rig]")
        time.sleep(0.5)
        leg.record("setting_on", leg.eval("document.querySelector('[data-rig]').getAttribute('aria-checked')"))
        leg.shot("setting")


def run(leg) -> None:
    _turn_on(leg)
    leg.goto("/")
    leg.dismiss_first_run()

    _send(leg, "Write the full release notes. [[stream: 70]]")
    seen = _watch(leg, "long")
    leg.record("long_start_visible", seen[-1]["first"] >= 0)
    leg.record("long_moves_up", any(b["top"] < a["top"] - 2 for a, b in pairwise(seen)))

    _send(leg, "And once more, for the changelog. [[stream: 70]]")
    seen = _watch(leg, "jump", lambda: _jump(leg))
    leg.record("jump_follows", seen[-1]["left"] <= 2)

    _send(leg, "One more time, for the website. [[stream: 70]]")
    leg.wait_for(f"({STATE})?.chars > 60 && ({STATE}).chars < 300", 30, "the reply's first lines")
    leg.cdp("Input.dispatchMouseEvent", type="mouseWheel", x=900, y=450, deltaX=0, deltaY=-500)
    seen = _watch(leg, "back", lambda: _jump(leg))
    leg.record("back_follows", seen[-1]["left"] <= 2)

    _send(leg, "Is the build ready?", "Checking the build first. > sleep 1 ; echo built | Lint passes. Starting the unit tests. > sleep 2 ; echo unit"
          " | {All green, so I can write it up.} One stale link, fixed. > echo links | " + ANSWER.replace("\\n", "\n"))
    seen = _watch(leg, "work")
    leg.record("work_start_visible", seen[-1]["first"] >= 0)
