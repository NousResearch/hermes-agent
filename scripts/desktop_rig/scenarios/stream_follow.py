"""Watch a long streamed reply and check the chat keeps following it.

Two disturbances a reader never caused, each during its own streamed reply (the fake model
answers ``[[stream: N]]`` with N lines, four a second):

1. Layout drift: the transcript's scrollTop drops 60px with no input, the way the browser's
   scroll anchoring / clamping moves it when rows above settle.
2. A draft: typed into the composer in three quick bursts mid-reply, then cleared.
3. A stationary click on the reply's text, then the same no-input drop.

After each, ``*_gap`` is the distance from the newest line to the bottom of the view a few
seconds later (0 = still following), and ``*_pill`` whether the jump-to-bottom pill shows:

    just desktop-rig shoot --run "$RUN" scripts/desktop_rig/scenarios/stream_follow.py \\
        --expect "head.drift_gap=0" --expect "head.draft_gap=0" --expect "head.click_drift_gap=0"
"""

import time

VIEWPORT = "document.querySelector('[data-slot=\"aui_thread-viewport\"]')"
GAP = f"(() => {{ const v = {VIEWPORT}; return v ? Math.round(v.scrollHeight - v.clientHeight - v.scrollTop) : null }})()"
CLEARANCE = "document.querySelector('[data-slot=\"aui_composer-clearance\"]')?.clientHeight ?? null"
DRAFT = "[...document.querySelectorAll('[contenteditable=\"true\"]')].map(e => e.innerText.length).join(',')"
PILL = "document.querySelector('.thread-jump-button')?.getAttribute('data-state') === 'in'"
COMPOSER = """(() => {
  const el = [...document.querySelectorAll('[contenteditable="true"]')].find(e => e.getBoundingClientRect().width > 200)
  if (!el) return false
  el.focus()
  return true
})()"""


def key(leg, name, code, vk, modifiers=0):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=name, code=code, windowsVirtualKeyCode=vk, modifiers=modifiers)


def send(leg, text):
    leg.wait_for(COMPOSER, 30, "the composer")
    leg.cdp("Input.insertText", text=text)
    key(leg, "Enter", "Enter", 13)


def wait_idle(leg, lines, timeout=150):
    leg.wait_text(f"Line {lines} of the long reply", timeout)
    settle(leg, 3)


def settle(leg, seconds):
    leg.eval(f"new Promise(r => setTimeout(r, {int(seconds * 1000)}))")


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

    # 1. Layout drift mid-reply.
    send(leg, f"{token} drift [[stream: 60]]")
    settle(leg, 8)
    leg.record("drift_gap_before", leg.eval(GAP))
    leg.eval(f"(() => {{ const v = {VIEWPORT}; v.scrollTop = v.scrollTop - 60; return v.scrollTop }})()")
    settle(leg, 5)
    leg.record("drift_gap", leg.eval(GAP))
    leg.record("drift_pill", leg.eval(PILL))
    leg.shot("1-after-layout-drift")
    wait_idle(leg, 60)

    # Back to the end the way a user does, so the draft leg starts parked on both legs.
    leg.eval("(async () => (await import('/src/store/thread-scroll.ts')).requestScrollToBottom())()")
    if leg.eval(PILL):
        leg.click(selector=".thread-jump-button")
    settle(leg, 2)

    # 2. A draft typed and cleared mid-reply.
    send(leg, f"{token} draft [[stream: 60]]")
    settle(leg, 8)
    leg.record("draft_gap_before", leg.eval(GAP))
    leg.record("clearance_before", leg.eval(CLEARANCE))
    leg.wait_for(COMPOSER, 30, "the composer")
    # Typed in three bursts 50 ms apart, each wrapping the composer one step taller.
    for _ in range(3):
        leg.cdp("Input.insertText", text="a draft typed while the reply streams " * 4)
        time.sleep(0.05)
    settle(leg, 3)
    leg.record("draft_gap_while_typing", leg.eval(GAP))
    leg.record("clearance_while_typing", leg.eval(CLEARANCE))
    leg.record("draft_chars", leg.eval(DRAFT))
    key(leg, "a", "KeyA", 65, modifiers=2)
    key(leg, "Backspace", "Backspace", 8)
    settle(leg, 5)
    leg.record("draft_gap", leg.eval(GAP))
    leg.record("draft_pill", leg.eval(PILL))
    leg.shot("2-after-draft-cleared")
    wait_idle(leg, 60)
    leg.eval("(async () => (await import('/src/store/thread-scroll.ts')).requestScrollToBottom())()")
    if leg.eval(PILL):
        leg.click(selector=".thread-jump-button")
    settle(leg, 2)

    # 3. A stationary click on reply text, then the same no-input drop.
    send(leg, f"{token} click [[stream: 60]]")
    settle(leg, 8)
    point = leg._center("[...document.querySelectorAll('p')].filter(p => /Line \\d+ of the long reply/.test(p.innerText)"
                        " && p.getBoundingClientRect().bottom < innerHeight - 200).slice(-1)")
    leg.record("click_on_text", point is not None)
    if point is not None:
        leg._press(point)
    leg.eval(f"(() => {{ const v = {VIEWPORT}; v.scrollTop = v.scrollTop - 60; return v.scrollTop }})()")
    settle(leg, 5)
    leg.record("click_drift_gap", leg.eval(GAP))
    leg.record("click_drift_pill", leg.eval(PILL))
    leg.shot("3-after-click-then-drift")
    wait_idle(leg, 60)
