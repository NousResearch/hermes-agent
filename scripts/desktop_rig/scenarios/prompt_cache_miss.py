"""The prompt-cache pill's miss drilldown through a whole chat: a hit, a miss after another upstream served
the request, a later reply that moves the deadline, a manual /compress, and a subagent's own miss.

The rig's fake model reports what each message scripts (``scripts/desktop_rig/fake_provider.py``: cache
reads/writes, the upstream, a delegate call). The pill only shows a countdown on a route with a known cache
window, and a loopback endpoint is a local server with no expiry, so the leg homes point the fake model at
``0x7f.0.0.1`` (127.0.0.1 in inet_aton form: no DNS, not classed as local; change ``base_url`` in
``seed.py::model_config`` for the run, then back). Records the pill's label and
whether it opens a menu, the drilldown after each step, and shoots the states:

    just desktop-rig shoot scripts/desktop_rig/scenarios/prompt_cache_miss.py \\
        --expect "head.menu=True" --expect "head.last_miss=Another upstream served it · likely" \\
        --expect "head.after_compress=Compaction · expected" --expect "head.children=True"

``FRAME`` is a hook a recorder replaces to grab frames between steps (``FRAME(leg, seconds)``).
"""

import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
PILL = """[...document.querySelectorAll('span')].find(e => e.children.length === 0
    && /^Cache( (live|cold)|$)/.test((e.textContent || '').trim()) && e.getBoundingClientRect().width > 0)"""
MENU = "document.querySelector('[role=\"menu\"]')"
DONE_COUNT = "document.body.innerText.split('done').length - 1"


def FRAME(leg, seconds=0.0):  # a recorder swaps it
    time.sleep(seconds)


def _key(leg, key, code, vk, text=None):
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code, windowsVirtualKeyCode=vk,
                **({"text": text} if text and kind == "keyDown" else {}))
    time.sleep(0.3)


def _type(leg, text):
    leg.eval(f"{VISIBLE}.focus()")
    leg.eval("document.execCommand('selectAll'); document.execCommand('delete')")
    for i in range(0, len(text), 8):
        leg.cdp("Input.insertText", text=text[i:i + 8])
        FRAME(leg)
    FRAME(leg, 0.4)
    _key(leg, "Enter", "Enter", 13, "\r")


def _send(leg, text, replies):
    _type(leg, text)
    leg.wait_for(f"{DONE_COUNT} >= {replies}", 90, f"reply {replies}")
    FRAME(leg, 1.5)  # the turn's closing usage frame


def _open(leg):
    if leg.eval(f"!!{MENU}"):
        return
    leg.eval(f"(() => {{ const p = {PILL}; (p.closest('button') || p).click() }})()")
    FRAME(leg, 0.8)


def _close(leg):
    if leg.eval(f"!!{MENU}"):
        _key(leg, "Escape", "Escape", 27)


def _last(leg):
    last = leg.dom_text('[data-testid="prompt-cache-miss-last"]')
    return last.rsplit(" · ", 1)[0] if last else None


def _drilldown(leg, key, shot):
    """Open the pill, record whether it is a menu and what it says, shoot, close."""
    leg.wait_for(f"!!{PILL}", 30, "the prompt-cache pill")
    leg.record(f"{key}_pill", leg.eval(f"{PILL}.innerText.trim()"))
    _open(leg)
    menu = leg.eval(f"(() => {{ const m = {MENU}; return m ? m.innerText : null }})()")
    leg.record(f"{key}_menu_text", menu)
    leg.record(key, _last(leg))
    leg.record(f"{key}_scope", leg.dom_text('[data-testid="prompt-cache-miss-scope"]'))
    FRAME(leg, 2.0)
    leg.shot(shot)
    _close(leg)
    return menu


def run(leg):
    _key(leg, "Escape", "Escape", 27)
    leg.goto("/")
    time.sleep(1.5)
    leg.dismiss_first_run()
    leg.wait_for(f"!!{VISIBLE}", 60, "the composer")
    FRAME(leg, 1.0)
    token, done = f"r{int(time.time())}", int(leg.eval(DONE_COUNT))
    turns = iter(range(done + 1, done + 100))

    _send(leg, f"{token} write the prefix [cache:0/9000] [upstream:Alpha]", next(turns))
    _send(leg, f"{token} read it back [cache:9000/400] [upstream:Alpha]", next(turns))
    leg.wait_for(f"!!{PILL}", 30, "the prompt-cache pill")
    leg.record("pill", leg.eval(f"{PILL}.innerText.trim()"))
    leg.shot("pill")

    # Another upstream served the next request and read nothing.
    _send(leg, f"{token} another upstream answers [cache:0/9400] [upstream:Beta]", next(turns))
    menu = _drilldown(leg, "last_miss", "drilldown")
    leg.record("menu", menu is not None)

    # A later reply reads the cache again: the deadline moves on (a minute later, so its clock time
    # changes), the last miss stays as it was.
    FRAME(leg, 65.0)
    _send(leg, f"{token} later reply [cache:9400/300] [upstream:Beta]", next(turns))
    after = _drilldown(leg, "after_later_reply", "later-reply")
    deadlines = [(text or "").split("\n")[1:2] for text in (menu, after)]
    leg.record("deadline_before", deadlines[0])
    leg.record("deadline_after", deadlines[1])
    leg.record("deadline_moved", bool(deadlines[0]) and deadlines[0] != deadlines[1])

    # A manual /compress rewrites the prefix: the next miss is expected, counted apart.
    _type(leg, "/compress")
    FRAME(leg, 0.5)
    _key(leg, "Escape", "Escape", 27)
    _key(leg, "Enter", "Enter", 13, "\r")
    FRAME(leg, 6.0)
    _send(leg, f"{token} after compaction [cache:0/4000]", next(turns))
    _drilldown(leg, "after_compress", "compaction")

    # A subagent writes its prefix, then misses on its own second request; the chat's drilldown counts it.
    # Its goal's first pair is also what the chat's completion turn (which quotes the goal) reads: a hit.
    _send(leg, f"{token} delegate [cache:4000/200] [delegate:child goal [cache:4200/100|0/9500] [tool]]",
          next(turns))
    deadline = time.time() + 90
    children = False
    while time.time() < deadline and not children:
        _open(leg)
        children = bool(leg.eval("!!document.querySelector('[data-testid=\"prompt-cache-miss-children\"]')"))
        if not children:
            _close(leg)
            FRAME(leg, 3.0)
    leg.record("children", children)
    leg.record("children_text", leg.dom_text('[data-testid="prompt-cache-miss-children"]'))
    _close(leg)
    _drilldown(leg, "final", "subagent")
