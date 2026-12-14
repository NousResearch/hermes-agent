"""A first brief on a clean home, then a specialist brought in without typing the brief again.

On a fresh rig home this sends one brief from the empty chat (no team, agent or role named first),
waits for the result, then creates a second agent ("researcher") through the gateway's own
`profiles.create`, starts a chat with it from its sidebar card's "+", drags the finished chat's
sidebar row onto that composer (the `@session` link the sidebar drag makes), adds one line and sends.
It records what the first-run landing said, both results, and that the second turn carried the link
to the first chat while the brief itself was typed once:

    just desktop-rig shoot scripts/desktop_rig/scenarios/first_brief_handoff.py \\
        --expect "x.first_result=True" --expect "x.specialist_chat=True" --expect "x.brief_linked=True" \\
        --expect "x.brief_retyped=False" --expect "x.second_in_specialist_chat=True"
"""

import json
import time

EDITOR = '[data-slot="composer-rich-input"]'
VISIBLE_EDITOR = f"[...document.querySelectorAll('{EDITOR}')].find(e => e.getBoundingClientRect().width > 0)"
SPECIALIST = "researcher"
ASK = " Check this list and add anything I would forget."
# The open chat shows the fake model's answer ("done") under the person's message.
REPLIED = ("[...document.querySelectorAll('[data-message-id]')].some(e => e.getBoundingClientRect().width > 0 "
           "&& /assistant/.test(e.dataset.messageId) && e.innerText.trim().startsWith('done'))")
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
    leg.wait_for(REPLIED, 90, "the first result")
    time.sleep(1.5)
    leg.record("first_result", True)
    first_route = leg.eval("location.hash")
    leg.record("first_route", first_route)
    leg.shot("first-result")

    created = leg.eval(f"""(async () => {{ const {{ host }} = await import('/src/sdk/index.ts');
        const routes = await host.profileRoutes(); const route = routes.find(r => r.profile === 'default') ?? routes[0];
        try {{ await host.requestProfile(route, 'profiles.create', {{ name: {json.dumps(SPECIALIST)} }}, 120000) }}
        catch (e) {{ if (!String(e).includes('exist')) throw e }}
        const p = await import('/src/store/profile.ts'); await p.refreshProfiles?.(); return true }})()""")
    leg.record("specialist_created", created)
    card = (f"[...document.querySelectorAll('[data-slot=\"agent-heading\"] .portal-agent-new')]"
            f".find(b => b.closest('[data-slot=\"agent-heading\"]').innerText.split('\\n')[0].trim() === {json.dumps(SPECIALIST)})")
    leg.eval("""(() => { const s = document.createElement('style');
        s.textContent = '.portal-agent-new { display: inline-flex !important; opacity: 1 !important }';
        document.head.append(s); return true })()""")  # the rig has no hover: show the card's "+"
    leg.wait_for(f"!!{card}", 90, "the researcher card's +")
    # The card's own button (aria-label "New chat with this agent: researcher"), pressed through its
    # click path: the hover-only "+" takes no synthetic mouse press on a rig with no hover.
    leg.record("specialist_button", leg.eval(f"{card}.getAttribute('aria-label')"))
    leg.eval(f"{card}.click()")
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
    leg.wait_for(REPLIED, 90, "the specialist's result")
    time.sleep(2.0)
    leg.record("second_result", True)
    leg.record("second_route", leg.eval("location.hash"))
    leg.record("second_in_specialist_chat", leg.eval(FOCUSED) == SPECIALIST)
    leg.shot("specialist-result")
