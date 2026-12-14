"""A first brief on a clean home, then a specialist brought in without typing the brief again.

On a fresh rig home this sends one brief from the empty chat (no team, agent or role named first)
and waits for the result (the rig's fake model answers a packing list). It then creates a second
agent ("researcher") the way a person does: the machine heading's "+" opens New agent, the name is
typed and Create agent pressed. It starts a chat with that agent from its sidebar card's "+"
(reached by keyboard focus: the rig has no hover), drags the finished chat's sidebar row onto that
composer (the `@session` link the sidebar drag makes), adds one line and sends. The specialist's
turn reads the linked chat through the real `session_search` tool and answers from what it read.
It records what the first-run landing said, both results, which list items the specialist's answer
quotes from the first result, the tool call in the specialist's stored transcript, and that the
brief itself was typed once:

    just desktop-rig shoot scripts/desktop_rig/scenarios/first_brief_handoff.py \\
        --expect "x.first_result=True" --expect "x.specialist_created_in_ui=True" \\
        --expect "x.specialist_chat=True" --expect "x.brief_linked=True" --expect "x.brief_retyped=False" \\
        --expect "x.read_linked_chat=True" --expect "x.reused_items=5" --expect "x.second_in_specialist_chat=True"
"""

import json
import os
import sqlite3
import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE_EDITOR = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
SPECIALIST = os.environ.get("RIG_SPECIALIST", "researcher")  # a repeat shoot on one rig needs a new name
ASK = " Check this list and add anything I would forget."
ITEMS = ["Laptop and charger", "Three shirts and a blazer", "Toiletry bag", "Passport and ID",
         "Phone charger and travel adapter"]
ASSISTANT = ("[...document.querySelectorAll('[data-message-id]')].filter(e => e.getBoundingClientRect().width > 0 "
             "&& /assistant/.test(e.dataset.messageId)).map(e => e.innerText).join('\\n')")


def _replied(marker: str) -> str:
    return f"({ASSISTANT}).includes({json.dumps(marker)})"
FOCUSED = "(async () => (await import('/src/store/focused-agent.ts')).$focusedAgentProfile.get())()"


def _enter(leg) -> None:
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)


def _row(token: str) -> str:
    return (f"[...document.querySelectorAll('[data-slot=\"row-button\"]')]"
            f".find(b => b.getBoundingClientRect().width > 0 && b.innerText.includes({json.dumps(token)}))")


def _drag(leg, source: str, target: str) -> None:
    a = leg._center(source)
    b = leg._center(target)
    if not a or not b:
        raise RuntimeError(f"[{leg.name}] drag ends missing: {a} -> {b}")
    leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=a[0], y=a[1])
    leg.cdp("Input.dispatchMouseEvent", type="mousePressed", x=a[0], y=a[1], button="left", buttons=1, clickCount=1)
    for i in range(1, 25):
        x = a[0] + (b[0] - a[0]) * i / 24
        y = a[1] + (b[1] - a[1]) * i / 24
        leg.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y, button="left", buttons=1)
        time.sleep(0.04)
    time.sleep(0.5)
    leg.cdp("Input.dispatchMouseEvent", type="mouseReleased", x=b[0], y=b[1], button="left", buttons=0, clickCount=1)
    time.sleep(1.0)


def _tool_read(leg, first_id: str) -> bool:
    """Whether the specialist's stored transcript holds a session_search call on the first chat."""
    db = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes" / "profiles" / SPECIALIST / "state.db"
    if not db.exists():
        return False
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT tool_calls FROM messages WHERE role = 'assistant' AND tool_calls IS NOT NULL").fetchall()
    finally:
        con.close()
    # Directly or through the tool_call bridge (session_search is deferred in Desktop sessions).
    return any("session_search" in (r[0] or "") and first_id in (r[0] or "") for r in rows)


def run(leg):
    token = f"r{int(time.time())}"
    brief = f"Draft a packing list for a three-day work trip ({token})."
    leg.goto("/")
    time.sleep(1.0)
    leg.dismiss_first_run()
    leg.goto("/")
    time.sleep(1.5)
    # The brief goes to the agent a new install starts with, whatever a repeat shoot left focused.
    leg.eval("document.querySelector('button[aria-label=\"New chat with this agent: Hermes\"]')?.click(); true")
    leg.wait_for(f"(async () => (await {FOCUSED}) === 'default')()", 30, "a new chat with Hermes")
    time.sleep(1.5)
    landing = leg.eval("document.querySelector('main')?.innerText ?? document.body.innerText")
    leg.record("landing_text", landing[:400])
    leg.record("landing_names_a_team", any(w in landing.lower() for w in ("team", "specialist", "role")))
    leg.shot("clean-landing")

    leg.eval(f"{VISIBLE_EDITOR}.focus()")
    leg.cdp("Input.insertText", text=brief)
    time.sleep(0.5)
    _enter(leg)
    leg.wait_for(f"!!{_row(token)}", 60, "the first chat in the sidebar")
    leg.wait_for(_replied(ITEMS[-1]), 90, "the first result")
    time.sleep(1.5)
    leg.record("first_result", True)
    first_route = leg.eval("location.hash")
    leg.record("first_route", first_route)
    leg.shot("first-result")

    # New agent, as a person makes one: the machine heading's "+", a name, Create agent.
    leg.eval("document.querySelector('.portal-device-add').setAttribute('data-rig', 'new-agent')")
    leg.click(selector='[data-rig="new-agent"]')
    leg.wait_text("Create agent", 30)
    leg.eval("document.querySelector('[role=dialog] input[placeholder=\\\"inbox-triage\\\"]').focus()")
    leg.cdp("Input.insertText", text=SPECIALIST)
    time.sleep(0.6)
    leg.shot("new-agent")
    leg.click("Create agent")
    heading = (f"[...document.querySelectorAll('[data-slot=\\\"agent-heading\\\"]')]"
               f".find(h => h.innerText.split('\\n')[0].trim() === {json.dumps(SPECIALIST)})")
    leg.wait_for(f"!!{heading} && !document.querySelector('[role=dialog]')", 120, "the researcher card")
    leg.record("specialist_created_in_ui", True)
    time.sleep(1.5)
    card = f"{heading}.querySelector('.portal-agent-new')"
    # The card's "+" shows on hover or keyboard focus; the rig has no hover, so it is reached by
    # keyboard focus and pressed with Enter, the same path a keyboard user takes.
    leg.eval(f"{card}.focus({{ focusVisible: true }})")
    time.sleep(0.4)
    leg.record("specialist_button", leg.eval(f"{card}.getAttribute('aria-label')"))
    leg.record("specialist_button_visible", leg.eval(f"getComputedStyle({card}).opacity") == "1")
    _enter(leg)
    # The card's "+" opens the agent's new chat as a tab: the focused chat now belongs to it.
    leg.wait_for(f"(async () => (await {FOCUSED}) === {json.dumps(SPECIALIST)})()", 60, "a new chat with the researcher")
    leg.wait_for(f"!!{VISIBLE_EDITOR}", 60, "the specialist's composer")
    time.sleep(1.5)
    leg.record("specialist_chat", leg.eval(FOCUSED) == SPECIALIST)

    _drag(leg, _row(token), VISIBLE_EDITOR)
    chip = leg.eval(f"{VISIBLE_EDITOR}.querySelector('[data-ref-kind=\"session\"]')?.dataset.refText ?? null")
    leg.record("session_chip", chip)
    # The chip names the first chat itself (`@session:`default/<its id>``), the one the brief is in.
    first_id = first_route.split("#/", 1)[-1].split("?", 1)[0]
    leg.record("brief_linked", bool(chip) and chip.startswith("@session:") and first_id in chip)
    leg.shot("brief-linked")

    leg.eval(f"(() => {{ const ed = {VISIBLE_EDITOR}; ed.focus(); const r = document.createRange(); r.selectNodeContents(ed); r.collapse(false); const s = getSelection(); s.removeAllRanges(); s.addRange(r); return true }})()")
    leg.cdp("Input.insertText", text=ASK)
    time.sleep(0.5)
    # What the person typed for the specialist: the composer's text with the link chip taken out.
    typed = leg.eval(f"(() => {{ const c = {VISIBLE_EDITOR}.cloneNode(true); c.querySelectorAll('[data-ref-kind]').forEach(e => e.remove()); return c.innerText.trim() }})()")
    leg.record("typed_for_specialist", typed)
    leg.record("brief_retyped", "packing list" in typed.lower())
    _enter(leg)
    leg.wait_for(_replied("I read the list in the linked chat"), 120, "the specialist's result")
    time.sleep(2.0)
    reply = leg.eval(ASSISTANT)
    leg.record("specialist_reply", reply[-600:])
    # Items of the first result that the specialist's answer quotes: none of them was typed here.
    leg.record("reused_items", sum(item in reply for item in ITEMS))
    leg.record("read_linked_chat", _tool_read(leg, first_id))
    leg.record("second_result", True)
    leg.record("second_route", leg.eval("location.hash"))
    leg.record("second_in_specialist_chat", leg.eval(FOCUSED) == SPECIALIST)
    leg.shot("specialist-result")
