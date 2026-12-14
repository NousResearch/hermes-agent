"""A stopped turn does not count toward retiring the example tasks; two finished chats do.

Needs examples on screen (run example_tasks.py first). Sends a `[slow]` message (the rig's fake
model then answers one word a second), presses Stop mid-answer, and records that the finished-chat
count did not move and the examples are still there. Then finishes two short chats and records that
the examples retire and the tray stops offering them. Run it last: it uses up the examples.

    just desktop-rig shoot scripts/desktop_rig/scenarios/example_tasks_interrupt.py --only <head> \\
        --expect "<head>.stopped_mid_turn=True" --expect "<head>.examples_after_stop=2" \\
        --expect "<head>.finished_after_stop=0" --expect "<head>.examples_after_two=0"
"""

import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE_EDITOR = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
EXAMPLES = '[data-slot="example-tasks"] [data-example]'
STOP = "[...document.querySelectorAll('button[aria-label=\"Stop\"]')].find(b => b.getBoundingClientRect().width > 0)"
FINISHED = "(async () => (await import('/src/store/guidance-ledger.ts')).$finishedTaskChats.get())()"
THREAD = "(document.querySelector('[data-slot=\"composer-bounds\"]')?.innerText ?? '')"


def _send(leg, text: str) -> None:
    leg.eval(f"{VISIBLE_EDITOR}.focus()")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.4)
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter", windowsVirtualKeyCode=13)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter", windowsVirtualKeyCode=13)


def _examples(leg) -> list[str]:
    return leg.eval(f"[...document.querySelectorAll('{EXAMPLES}')].map(e => e.dataset.example)")


def _finish_chat(leg, token: str) -> None:
    leg.goto("/")
    time.sleep(1.5)
    _send(leg, f"Say hi {token}")
    leg.wait_for(f"!{STOP} && {THREAD}.includes('{token}') && {THREAD}.split('\\n').some(l => l.trim() === 'done')",
                 60, "a finished answer")
    time.sleep(1.5)


def run(leg):
    token = f"r{int(time.time())}"
    # The ledger is only read, never edited: run it once per fresh `up`, after example_tasks.py.
    leg.goto("/")
    time.sleep(1.5)
    before = _examples(leg)
    leg.record("examples_before", len(before))
    leg.record("finished_before", leg.eval(FINISHED))

    _send(leg, f"[slow] Plan my week {token}")
    leg.wait_for(f"!!{STOP}", 30, "the Stop button")
    leg.wait_for("document.body.innerText.includes('working working')", 30, "the answer streaming")
    leg.shot("turn-running")
    leg.eval(f"{STOP}.click()")
    leg.wait_for(f"!{STOP}", 30, "the turn to stop")
    time.sleep(2.0)
    leg.record("stopped_mid_turn", leg.eval("!document.body.innerText.includes('working ' .repeat(39))"))
    leg.shot("turn-stopped")
    leg.record("finished_after_stop", leg.eval(FINISHED))

    leg.goto("/")
    time.sleep(1.5)
    after = _examples(leg)
    leg.record("examples_after_stop", len(after))
    leg.shot("examples-after-stop")

    _finish_chat(leg, f"{token}a")
    leg.record("finished_after_one", leg.eval(FINISHED))
    leg.goto("/")
    time.sleep(1.5)
    # One finished chat is not enough: the examples retire only after the second.
    leg.record("examples_after_one", len(_examples(leg)))
    leg.shot("examples-after-one")
    _finish_chat(leg, f"{token}b")
    leg.record("finished_after_two", leg.eval(FINISHED))
    leg.goto("/")
    time.sleep(1.5)
    leg.record("examples_after_two", len(_examples(leg)))
    leg.click(selector='[data-nav-spot="notifications"]')
    leg.wait_for("!!document.querySelector('[data-slot=\"notification-tray\"]')", 15, "the tray")
    time.sleep(0.8)
    leg.record("tray_offers_after_two", leg.eval(
        "document.querySelector('[data-slot=\"notification-tray\"]').innerText.includes('Show example tasks')"))
    leg.cdp("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    leg.cdp("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape", windowsVirtualKeyCode=27)
    time.sleep(0.8)
    leg.shot("examples-retired")
