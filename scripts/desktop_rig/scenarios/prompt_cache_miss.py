"""The prompt-cache pill's miss drilldown after a scripted hit and a cold read nobody announced.

The rig's fake model reports the cache use a message scripts (``[cache:<read>/<write>]``): the first
turn writes the prefix, the second reads it back, the third comes back cold although Hermes resent
the whole previous prompt. The pill only shows on a hosted route (a loopback endpoint has no cache
clock), so the leg homes point the fake model at ``127.0.0.1.nip.io``. Records the pill's label,
whether it opens a menu, and the drilldown's text:

    just desktop-rig shoot scripts/desktop_rig/scenarios/prompt_cache_miss.py \\
        --expect "head.menu=True" --expect "head.last_miss=provider dropped it · cause unknown"
"""

import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
PILL = """[...document.querySelectorAll('[data-slot="statusbar"] button, [data-slot="statusbar"] span')]
    .find(e => /^Cache (live|cold)/.test((e.innerText || '').trim()) && e.getBoundingClientRect().width > 0)"""


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.3)


DONE_COUNT = "document.body.innerText.split('done').length - 1"


def _send(leg, text, replies):
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.4)
    _key(leg, "Enter", "Enter", 13, "\r")
    leg.wait_for(f"{DONE_COUNT} >= {replies}", 60, f"reply {replies}")
    time.sleep(1.5)  # the turn's closing usage frame


def run(leg):
    _key(leg, "Escape", "Escape", 27)
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    token, base = f"r{int(time.time())}", int(leg.eval(DONE_COUNT))
    _send(leg, f"{token} first turn [cache:0/9000]", base + 1)
    _send(leg, f"{token} second turn [cache:9000/400]", base + 2)
    _send(leg, f"{token} third turn [cache:0/9400]", base + 3)
    leg.wait_for(f"!!{PILL}", 30, "the prompt-cache pill")
    leg.record("pill", leg.eval(f"{PILL}.innerText.trim()"))
    leg.shot("pill")
    leg.eval(f"(() => {{ const p = {PILL}; (p.closest('button') || p).click() }})()")
    time.sleep(1.0)
    menu = leg.eval("""(() => { const m = document.querySelector('[role="menu"]');
        return m ? m.innerText : null })()""")
    leg.record("menu", menu is not None)
    leg.record("menu_text", menu)
    last = leg.dom_text('[data-testid="prompt-cache-miss-last"]')
    leg.record("last_miss", last.rsplit(" · ", 1)[0] if last else None)
    leg.shot("drilldown")
    _key(leg, "Escape", "Escape", 27)
